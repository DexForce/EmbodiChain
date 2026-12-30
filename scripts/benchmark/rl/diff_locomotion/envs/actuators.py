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
"""Differentiable, CUDA-Graph-safe actuator models aligned with Isaac Lab v3.0.0.

All actuator models map desired joint positions ``q_des`` and current joint state
``(q, qd)`` to applied joint torques ``tau`` in pure PyTorch with full autograd
support and branchless state updates (no GPU->CPU syncs, safe for CUDA Graph
capture and checkpoint replay).

Actuator models adapted from Isaac Lab v3.0.0:
- ``IdealPDActuator``: explicit PD + symmetric box effort clamp.
- ``DCMotorActuator``: four-quadrant linear torque-speed saturation envelope.
- ``DelayedPDActuator``: per-environment configurable physics-step command delay.
- ``RemotizedPDActuator``: delayed PD with angle-dependent lookup-table effort limits.
- ``ActuatorNetMLPActuator``: Unitree Go1 3-step history MLP + DC-motor saturation.
- ``ActuatorNetLSTMActuator``: ANYdrive 3.0 2-layer LSTM (pure PyTorch unrolled cell) + DC-motor saturation.
- ``CompositeDiffActuator``: combines multiple per-joint-group actuators (e.g. Spot hip + knee).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from .actuator_nets import ActuatorNetLSTMActuator, ActuatorNetMLPActuator
from .motors import (
    DCMotorActuator,
    DelayedPDActuator,
    DiffActuator,
    IdealPDActuator,
    RemotizedPDActuator,
)
from .spec import find_matching_indices

__all__ = [
    "DiffActuator",
    "IdealPDActuator",
    "DCMotorActuator",
    "DelayedPDActuator",
    "RemotizedPDActuator",
    "ActuatorNetMLPActuator",
    "ActuatorNetLSTMActuator",
    "CompositeDiffActuator",
    "build_diff_actuator",
]

_DRIVES = {
    "ideal_pd": IdealPDActuator,
    "dc_motor": DCMotorActuator,
    "delayed_pd": DelayedPDActuator,
    "remotized_pd": RemotizedPDActuator,
    "actuator_net_mlp": ActuatorNetMLPActuator,
    "actuator_net_lstm": ActuatorNetLSTMActuator,
}


class CompositeDiffActuator(DiffActuator):
    """Dispatches disjoint joint groups to separate differentiable actuators."""

    def __init__(
        self,
        *,
        num_envs: int,
        num_joints: int,
        device: torch.device,
        groups: Sequence[tuple[Sequence[int], DiffActuator]],
    ) -> None:
        super().__init__(num_envs, num_joints, device)
        self.sub_actuators = nn.ModuleList()
        self._group_idx: list[torch.Tensor] = []
        self._proj_mats: list[torch.Tensor] = []
        covered: set[int] = set()
        for idxs, act in groups:
            idx_list = [int(i) for i in idxs]
            if not idx_list:
                continue
            covered.update(idx_list)
            self.sub_actuators.append(act)
            idx_t = torch.tensor(idx_list, dtype=torch.long, device=device)
            self._group_idx.append(idx_t)
            proj = torch.zeros(
                (len(idx_list), num_joints), dtype=torch.float32, device=device
            )
            for k, j in enumerate(idx_list):
                proj[k, j] = 1.0
            self._proj_mats.append(proj)
        if len(covered) != num_joints:
            raise ValueError(
                f"CompositeDiffActuator must cover all {num_joints} joints, covered {len(covered)}"
            )

    def reset_all(
        self,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        for act in self.sub_actuators:
            act.reset_all(generator, enable_dr=enable_dr)

    def reset_done(
        self,
        done_mask: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        enable_dr: bool = True,
    ) -> None:
        for act in self.sub_actuators:
            act.reset_done(done_mask, generator, enable_dr=enable_dr)

    def compute(
        self,
        q_des: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
    ) -> torch.Tensor:
        tau_total: torch.Tensor | None = None
        for idx_t, proj, act in zip(
            self._group_idx, self._proj_mats, self.sub_actuators, strict=True
        ):
            sub_tau = act.compute(q_des[:, idx_t], q[:, idx_t], qd[:, idx_t])
            contrib = torch.matmul(sub_tau, proj)
            tau_total = contrib if tau_total is None else (tau_total + contrib)
        assert tau_total is not None
        return tau_total

    def state_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = []
        for act in self.sub_actuators:
            out.extend(act.state_tensors())
        return tuple(out)

    def restore_state_tensors(self, tensors: Sequence[torch.Tensor]) -> int:
        offset = 0
        for act in self.sub_actuators:
            consumed = act.restore_state_tensors(tensors[offset:])
            offset += consumed
        return offset

    def state_meta(self) -> dict[str, Any]:
        return {"sub_meta": [act.state_meta() for act in self.sub_actuators]}

    def restore_state_meta(self, meta: Mapping[str, Any]) -> None:
        sub_meta = meta.get("sub_meta", [])
        for act, m in zip(self.sub_actuators, sub_meta, strict=False):
            act.restore_state_meta(m)

    def detach_state(self) -> None:
        for act in self.sub_actuators:
            act.detach_state()


def build_diff_actuator(
    cfg: Mapping[str, Any],
    *,
    joint_names: Sequence[str],
    num_envs: int,
    device: torch.device,
    q_default: torch.Tensor,
) -> DiffActuator:
    """Construct the configured joint controller and its replay state.

    Args:
        cfg: Controller settings, optionally grouped by joint pattern.
        joint_names: Actuated joints in policy order.
        num_envs: Number of parallel scenes.
        device: Device for controller state.
        q_default: Reference position for each joint.

    Returns:
        A controller for all actuated joints.
    """
    kind = str(cfg["type"]).lower()
    if kind == "composite":
        groups: list[tuple[list[int], DiffActuator]] = []
        for gcfg in cfg["groups"]:
            idxs = find_matching_indices(joint_names, gcfg["joint_patterns"])
            sub_names = [joint_names[i] for i in idxs]
            sub_qdef = q_default[idxs]
            sub_act = build_diff_actuator(
                gcfg,
                joint_names=sub_names,
                num_envs=num_envs,
                device=device,
                q_default=sub_qdef,
            )
            groups.append((idxs, sub_act))
        return CompositeDiffActuator(
            num_envs=num_envs, num_joints=len(joint_names), device=device, groups=groups
        )

    if kind not in _DRIVES:
        raise ValueError(f"Unknown differentiable actuator type {kind!r}")
    # Group selectors belong to the composite, not the joint controller.
    options = {
        key: value
        for key, value in cfg.items()
        if key not in ("type", "joint_patterns")
    }
    if kind in ("delayed_pd", "remotized_pd"):
        options["q_default"] = q_default
    return _DRIVES[kind](
        joint_names=joint_names, num_envs=num_envs, device=device, **options
    )
