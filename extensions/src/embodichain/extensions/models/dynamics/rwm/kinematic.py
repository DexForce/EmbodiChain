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

"""Kinematic-feature dynamics with heading-frame state increments.

The architecture follows SuperMimic's fixed-period state prediction recipe.
Geometry and feature evaluation use EmbodiChain's differentiable tree kinematics.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import MISSING, asdict
from typing import Any, Literal

import torch
from torch import nn

from embodichain.compute.kinematics import (
    TreeKinematics,
    matrix_product,
    matrix_vector_product,
    heading_rotation,
    heading_kinematic_features,
)
from embodichain.learning.models.mlp import MLP
from embodichain.learning.models.normalizer import EmpiricalNormalizer
from embodichain.utils import configclass
from .robot_state import (
    _parts,
    _body,
    rotation_exp,
    rotation_log,
    integrate_robot_state,
    robot_state_error,
)

__all__ = [
    "build_transition_model",
    "KinematicWorldModelCfg",
    "KinematicWorldModel",
    "heading_state_increment",
    "integrate_heading_state",
]


# Heading features, or paired body-frame origins and relative velocities.
_Features = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


def heading_state_increment(
    state: torch.Tensor, next_state: torch.Tensor
) -> torch.Tensor:
    """Encode displacement/velocity in heading axes and angular velocity in body axes.

    Args:
        state: Canonical matrix-based robot states, width ``18 + 2*J``.
        next_state: Aligned states with the same shape.

    Returns:
        Increments of width ``12 + 2*J``. Rotation is a right-multiplied
        axis-angle increment; angular velocity compares each state's own body frame.
    """
    if state.shape != next_state.shape:
        raise ValueError("Current and next state shapes must match")
    p, r, v, w, q, qd = _parts(state)
    p1, r1, v1, w1, q1, qd1 = _parts(next_state)
    h = heading_rotation(r)
    return torch.cat(
        (
            _body(h, p1 - p),
            rotation_log(matrix_product(r.transpose(-1, -2), r1)),
            _body(h, v1 - v),
            _body(r1, w1) - _body(r, w),
            q1 - q,
            qd1 - qd,
        ),
        -1,
    )


def integrate_heading_state(
    state: torch.Tensor, increment: torch.Tensor
) -> torch.Tensor:
    """Integrate heading-frame increments without detaching either input.

    Args:
        state: Canonical states with world root-origin velocity.
        increment: Aligned increments of width ``state.shape[-1] - 6``.

    Returns:
        Newly allocated canonical states with proper rotation matrices.
    """
    if increment.shape != state.shape[:-1] + (state.shape[-1] - 6,):
        raise ValueError("Increment shape does not match robot state")
    p, r, v, w, q, qd = _parts(state)
    dp, dr, dv, dw, dq, dqd = increment.split(
        (3, 3, 3, 3, q.shape[-1], q.shape[-1]), -1
    )
    h = heading_rotation(r)
    r1 = matrix_product(r, rotation_exp(dr))
    world = lambda rotation, value: matrix_vector_product(rotation, value)
    return torch.cat(
        (
            p + world(h, dp),
            r1.flatten(-2),
            v + world(h, dv),
            world(r1, _body(r, w) + dw),
            q + dq,
            qd + dqd,
        ),
        -1,
    )


@configclass
class KinematicWorldModelCfg:
    """Configure a fixed-period kinematic-feature dynamics network.

    Joint order, resting pose and action semantics form checkpoint identity.
    The default three 2048-wide SiLU layers match the G1 integration baseline.
    Set ``semi_implicit`` to the fraction of the new velocity in the drift
    to predict residual position increments. A positive ``body_loss`` adds
    displacement-normalized position error on ``body_links`` in world axes.
    """

    joint_names: tuple[str, ...] = ()
    resting_position: tuple[float, ...] = ()
    action_dim: int = MISSING
    context_dim: int = MISSING
    hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    step_dt: float = 0.02
    action_semantics: str = "normalized_joint_position_setpoint"
    normalization_epsilon: float = 1e-3
    amp_bfloat16: bool = False
    semi_implicit: float | None = None
    body_loss: float = 0.0
    body_links: tuple[str, ...] = ()


class KinematicWorldModel(nn.Module):
    """Predict next states from full-body features, controls and physical context.

    Args:
        urdf: Robot geometry XML. Only kinematic fields enter computation.
        cfg: Ordered joints, control identity and network configuration.

    Input statistics use a quadratic epsilon and clipping at ten standard
    deviations. Output statistics scale the predicted 70-dimensional increment
    for a 29-joint robot. Statistics change only through explicit measured-data
    updates. FK geometry is cached once per device, outside repeated tensor work.
    """

    _first_order = False

    @contextmanager
    def first_order_updates(self) -> Iterator[None]:
        """Allow specialized first-order kernels during a training update.

        Enclose both forward and backward, including graph capture. Use the
        default Torch path for higher derivatives or batched cotangents
        (``torch.autograd.grad`` with ``is_grads_batched=True``).
        This execution hint is local to the model and never checkpointed.
        """
        previous = self._first_order
        self._first_order = True
        try:
            yield
        finally:
            self._first_order = previous

    def __init__(self, urdf: str, cfg: KinematicWorldModelCfg) -> None:
        super().__init__()
        cfg.validate()
        if (
            not cfg.joint_names
            or len(set(cfg.joint_names)) != len(cfg.joint_names)
            or len(cfg.resting_position) != len(cfg.joint_names)
            or type(cfg.action_dim) is not int
            or cfg.action_dim < 1
            or type(cfg.context_dim) is not int
            or cfg.context_dim < 0
            or not cfg.hidden_dims
            or any(type(w) is not int or w < 1 for w in cfg.hidden_dims)
            or not 0 < cfg.step_dt < float("inf")
            or not cfg.action_semantics
            or (cfg.semi_implicit is not None and not 0 < cfg.semi_implicit <= 1.0)
            or not 0 <= cfg.body_loss < float("inf")
            or bool(cfg.body_loss) != bool(cfg.body_links)
            or len(set(cfg.body_links)) != len(cfg.body_links)
        ):
            raise ValueError("Invalid kinematic world model configuration")
        self.cfg, self.urdf = cfg, urdf
        self.body_frame = getattr(cfg, "body_frame", False)
        self._trees: dict[torch.device, tuple[TreeKinematics, torch.Tensor]] = {}
        tree, _ = self._geometry(torch.device("cpu"))
        self.state_dim = 18 + 2 * len(cfg.joint_names)
        self.increment_dim = self.state_dim - 6
        self.feature_dim = (
            13 + 2 * len(cfg.joint_names) + 6 * (len(tree.moving_link_names) - 1)
        )
        self.input_dim = self._input_features() + cfg.action_dim + cfg.context_dim
        # The all-link heading representation can share origins with the body loss.
        self._reuse_body_positions = bool(
            cfg.body_loss and self._input_features() == self.feature_dim
        )
        self.register_buffer(
            "resting_position", torch.tensor(cfg.resting_position, dtype=torch.float32)
        )
        self.input_normalizer = EmpiricalNormalizer(
            self.input_dim, cfg.normalization_epsilon, variance_epsilon=True, clip=10.0
        )
        self.output_normalizer = EmpiricalNormalizer(
            self.increment_dim, 1e-4, variance_epsilon=True
        )
        self.semi_implicit = self._drift_weight()
        if self.semi_implicit is not None:
            self.increment_normalizer = EmpiricalNormalizer(
                self.increment_dim, 1e-4, variance_epsilon=True
            )
        if cfg.body_loss:
            self.register_buffer(
                "body_indices", tree.link_indices(cfg.body_links), persistent=False
            )
            self.register_buffer("body_squared_sum", torch.zeros(()))
            self.register_buffer("body_count", torch.zeros((), dtype=torch.long))
        self._build_network()
        self._statistics_frozen = False

    def _drift_weight(self) -> float | None:
        return self.cfg.semi_implicit

    def _input_features(self) -> int:
        return self.feature_dim

    def _build_network(self) -> None:
        self.net = MLP(
            self.input_dim, self.increment_dim, self.cfg.hidden_dims, activation="silu"
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def _geometry(self, device: torch.device) -> tuple[TreeKinematics, torch.Tensor]:
        if device not in self._trees:
            tree = TreeKinematics(
                self.urdf, self.cfg.joint_names, device=device, use_warp=True
            )
            self._trees[device] = tree, tree.link_indices(tree.moving_link_names[1:])
        return self._trees[device]

    def features(self, state: torch.Tensor) -> torch.Tensor:
        """Return differentiable heading-frame root/joint/link features."""
        return self._features_and_positions(state)[0]

    def _features_and_positions(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Share the same world origins between heading features and supervision."""
        if (
            state.ndim < 2
            or state.shape[-1] != self.state_dim
            or state.dtype != torch.float32
        ):
            raise ValueError(f"State must be FP32 with width {self.state_dim}")
        p, r, v, w, q, qd = _parts(state)
        tree, moving = self._geometry(state.device)
        links = tree.evaluate(p, r, q, v, w, qd)
        features = heading_kinematic_features(
            p,
            r,
            v,
            w,
            q,
            qd,
            self.resting_position,
            links.position.index_select(-2, moving),
            links.linear_velocity.index_select(-2, moving),
        )
        return features, links.position

    def inputs(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        features: _Features | None = None,
    ) -> torch.Tensor:
        """Encode aligned states, executed setpoints and recorded physical context."""
        if context is None and self.cfg.context_dim == 0:
            context = state.new_empty(state.shape[:-1] + (0,))
        for name, value, width in (
            ("action", action, self.cfg.action_dim),
            ("context", context, self.cfg.context_dim),
        ):
            if (
                value is None
                or value.shape != state.shape[:-1] + (width,)
                or value.dtype != torch.float32
                or value.device != state.device
            ):
                raise ValueError(f"{name} must be aligned FP32 data with width {width}")
        features = self._network_features(state, features, action, context)
        if (
            features.shape != state.shape[:-1] + (self._input_features(),)
            or features.dtype != torch.float32
            or features.device != state.device
        ):
            raise ValueError(
                "Precomputed kinematic features must be aligned FP32 tensors."
            )
        return torch.cat((features, action, context), -1)

    def _network_features(
        self,
        state: torch.Tensor,
        features: _Features | None,
        action: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(features, tuple):
            raise ValueError("Local origins require structured contact features")
        return self.features(state) if features is None else features

    def _correct(
        self, state: torch.Tensor, delta: torch.Tensor, direction: float
    ) -> torch.Tensor:
        # Remove the velocity drift when fitting residuals, add the same
        # drift when predicting. Work in the model's own increment frames.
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

    def _integrate(self, state: torch.Tensor, increment: torch.Tensor) -> torch.Tensor:
        if self.semi_implicit is not None:
            increment = self._correct(state, increment, 1.0)
        if self.body_frame:
            return integrate_robot_state(state, increment)
        return integrate_heading_state(state, increment)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        features: _Features | None = None,
    ) -> torch.Tensor:
        """Advance one period; optionally reuse graph-connected task FK features.

        Precomputed features must use this model's geometry, joint order and
        resting pose. Body-frame contact models can instead accept a pair of
        moving-link positions and relative velocities in pelvis coordinates.
        Normalization and integration retain FP32 arithmetic.
        """
        with torch.autocast(state.device.type, enabled=False):
            normalized = self.input_normalizer(
                self.inputs(state, action, context, features=features)
            )
        amp = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.cfg.amp_bfloat16 and state.is_cuda
            else nullcontext()
        )
        with amp:
            prediction = self.net(normalized)
        with torch.autocast(state.device.type, enabled=False):
            increment = (
                prediction.float() * self.output_normalizer.scale
                + self.output_normalizer.mean
            )
            return self._integrate(state, increment)

    @torch.no_grad()
    def update_normalization(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> None:
        """Merge measured training transitions; validation and imagined data stay excluded."""
        if self._statistics_frozen:
            raise RuntimeError("World model normalization is frozen during prediction")
        features = None
        if self._reuse_body_positions:
            features, origins = self._features_and_positions(state)
        self.input_normalizer.update(
            self.inputs(state, action, context, features=features).reshape(
                -1, self.input_dim
            )
        )
        increment = self.state_error(next_state, state)
        if self.semi_implicit is not None:
            self.increment_normalizer.update(increment.reshape(-1, self.increment_dim))
            increment = self._correct(state, increment, -1.0)
        self.output_normalizer.update(increment.reshape(-1, self.increment_dim))
        if self.cfg.body_loss:
            current = (
                origins.index_select(-2, self.body_indices)
                if self._reuse_body_positions
                else self._positions(state)
            )
            displacement = self._positions(next_state) - current
            self.body_squared_sum.add_(displacement.square().sum())
            self.body_count.add_(displacement.numel())

    def _positions(self, state: torch.Tensor) -> torch.Tensor:
        tree, _ = self._geometry(state.device)
        p, r, _, _, q, _ = _parts(state)
        return tree.positions(p, r, q, link_indices=self.body_indices)

    def _body_error(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Estimate the one-step displacement RMS exclusively from measurements.
        # The 1 mm floor bounds the penalty on stationary training batches.
        scale2 = (self.body_squared_sum / self.body_count.clamp_min(1)).clamp_min(1e-6)
        if positions is None:
            positions = self._positions(predicted)
        difference = positions - self._positions(target.detach())
        return difference.square().mean((-1, -2)) / scale2

    def state_error(
        self, predicted: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Measure error in the same axes as the predicted state increments."""
        if self.body_frame:
            return robot_state_error(predicted, target)
        return heading_state_increment(target, predicted)

    def error_scale(self) -> torch.Tensor:
        """Return measured increment scales including the quadratic epsilon."""
        if self.semi_implicit is not None:
            return self.increment_normalizer.scale
        return self.output_normalizer.scale

    def get_extra_state(self) -> dict[str, Any]:
        """Save geometry and state/control identity beside trainable weights."""
        config = self.cfg.to_dict()
        if self.cfg.semi_implicit is None:
            config.pop("semi_implicit")
        if not self.cfg.body_loss:
            config.pop("body_loss")
            config.pop("body_links")
        return {
            "format": "kinematic-world-model-v1",
            "config": config,
            "urdf": self.urdf,
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Require the same geometry, state layout and control semantics on load."""
        if state != self.get_extra_state():
            raise ValueError("Kinematic world model checkpoint contract differs")


def build_transition_model(
    urdf: str,
    cfg: KinematicWorldModelCfg,
    *,
    device: torch.device,
    kind: Literal["kinematic", "structured"],
    substeps: int,
    hidden_norm: str | None = None,
    body_frame: bool = False,
    drive_features: tuple[tuple[float, float, float, float], ...] = (),
) -> KinematicWorldModel:
    """Construct dynamics on the target device before graph capture.

    Both variants share the robot layout and control period in the config.
    Structured dynamics also integrate substeps within each control period.
    Set body_frame to express all base increments in the current pelvis
    frame. Supplying a per-joint (action scale, Kp, Kd, effort limit) table
    enables contact and drive features. The recorded context must then hold
    the encoder bias in columns one through the number of joints.
    """
    if kind == "structured":
        from ._structured import StructuredCfg, StructuredModel

        if hidden_norm not in ("layer", "rms") or substeps < 1:
            raise ValueError(
                "Structured dynamics need a hidden norm and positive substeps"
            )
        settings = StructuredCfg(
            **asdict(cfg),
            hidden_norm=hidden_norm,
            substeps=substeps,
            body_frame=body_frame,
            drive_features=drive_features,
        )
        model = StructuredModel(urdf, settings).to(device)
        if not cfg.body_loss and not drive_features:
            return model
    elif (
        kind == "kinematic"
        and hidden_norm is None
        and not (body_frame or drive_features)
    ):
        model = KinematicWorldModel(urdf, cfg).to(device)
    else:
        raise ValueError("Expected kinematic dynamics without hidden normalization")
    # A resumed fit may enter a full graph before its first normalization update.
    model._geometry(model.resting_position.device)
    return model
