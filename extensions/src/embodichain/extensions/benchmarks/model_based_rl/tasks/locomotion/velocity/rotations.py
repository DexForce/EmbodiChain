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
"""Scalar-first quaternion operations shared by kinematics and learned dynamics."""

from __future__ import annotations

import torch

__all__ = [
    "quat_wxyz_to_mat",
    "quat_normalize",
    "quat_conj",
    "quat_mul",
    "quat_exp",
    "quat_log",
]


def quat_wxyz_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Convert scalar-first quaternions to rotation matrices.

    Args:
        q: Quaternions with four components on the last axis.

    Returns:
        Matrices of shape (..., 3, 3).
    """
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize quaternions along the last axis.

    Args:
        q: Scalar-first quaternions.
        eps: Lower bound on the divisor.

    Returns:
        Normalized values with the input shape.
    """
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(eps)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Conjugate each quaternion.

    Args:
        q: Scalar-first quaternions.

    Returns:
        Values with the vector components negated.
    """
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Compose rotations with the Hamilton product.

    Args:
        q1: Left operand in scalar-first order.
        q2: Right operand in scalar-first order.

    Returns:
        Product in scalar-first order.
    """
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_exp(rotvec: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert rotation vectors to quaternions.

    Args:
        rotvec: Axis times angle in radians.
        eps: Lower bound for normalization.

    Returns:
        Scalar-first unit quaternions.
    """
    half = 0.5 * rotvec
    angle = torch.linalg.norm(half, dim=-1, keepdim=True)
    small = angle < 1e-4
    scale = torch.where(
        small,
        1.0 - angle.square() / 6.0,
        torch.sin(angle) / angle.clamp_min(eps),
    )
    return quat_normalize(torch.cat((torch.cos(angle), half * scale), dim=-1), eps=eps)


def quat_log(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert quaternions to shortest rotation vectors.

    Args:
        q: Scalar-first quaternions.
        eps: Lower bound for normalization.

    Returns:
        Axis times angle in radians.
    """
    qn = quat_normalize(q, eps=eps)
    sign = torch.where(qn[..., :1] < 0.0, -1.0, 1.0)
    qn = qn * sign
    w = qn[..., :1].clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    v = qn[..., 1:]
    v_norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    angle = torch.atan2(v_norm, w)
    small = v_norm < 1e-4
    scale = torch.where(
        small,
        2.0 * (1.0 + v_norm.square() / 6.0),
        2.0 * angle / v_norm.clamp_min(eps),
    )
    return v * scale
