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

"""Articulated-hand adapter and device-side trial observations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
import torch

from embodichain.compute.kinematics.hand import HandFK
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
)
from embodichain.robot_registry import (
    _validate_gripper_drive_value,
    _validate_gripper_transform,
)

if TYPE_CHECKING:
    from .grasp_validation import GraspValidator

__all__: list[str] = []


def _array(value: ArrayLike | torch.Tensor) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


class _DexterousHand:
    """Bind one independent URDF and two opposed sets of contact links."""

    def __init__(
        self,
        hand_urdf: str | Path,
        palm_link: str,
        joint_names: Sequence[str],
        palm_from_tcp: ArrayLike,
        palm_from_contact_frame: ArrayLike,
        contact_groups: Sequence[Sequence[str]],
        stiffness: float,
        damping: float,
        max_effort: float,
        friction: float,
    ) -> None:
        source = Path(hand_urdf).expanduser().resolve(strict=True)
        self.kin = HandFK(source, active_names=joint_names)
        self.root_link = palm_link
        self.default_root_from_tcp = _validate_gripper_transform(
            _array(palm_from_tcp).tolist()
        )
        self.root_from_contact_frame = _validate_gripper_transform(
            _array(palm_from_contact_frame).tolist()
        )
        if len(contact_groups) != 2 or not all(contact_groups):
            raise ValueError("Provide two nonempty opposing contact groups.")
        left, right = map(tuple, contact_groups)
        self.links = tuple(dict.fromkeys((*left, *right, palm_link)))
        if len(set((*left, *right))) != len(left) + len(right):
            raise ValueError("A contact link must occur in only one group.")
        if not set(self.links).issubset(self.kin.link_names):
            raise ValueError("The palm or a contact group refers to an unknown link.")
        self.split = len(left)
        self.stop = len(left) + len(right)
        self.palm = self.links.index(palm_link)
        friction = _validate_gripper_drive_value("friction", friction)
        passive = [j for j in self.kin.full_names if j not in self.kin.active_names]
        self.robot = RobotCfg(
            uid="hand",
            fpath=str(source),
            control_parts={"eef": list(self.kin.active_names)},
            solver_cfg={},
            root_props=ArticulationRootPropertiesCfg(
                fixed_base=True, min_position_iters=16, min_velocity_iters=4
            ),
            joint_drive_props=JointDrivePropertiesCfg(
                drive_type="force",
                target_mode={
                    "eef": "position_velocity",
                    **{re.escape(j): "none" for j in passive},
                },
                stiffness={
                    "eef": _validate_gripper_drive_value("stiffness", stiffness)
                },
                damping={"eef": _validate_gripper_drive_value("damping", damping)},
                max_effort={
                    "eef": _validate_gripper_drive_value("max_effort", max_effort)
                },
            ),
            attrs=RigidBodyPhysicsCfg.from_dict(
                {
                    "material_props": {
                        "static_friction": friction,
                        "dynamic_friction": friction,
                    }
                }
            ),
        )
        # Resting state for placement sampling, including nonzero mimic offsets.
        rest = self.kin.expand(np.clip(0.0, *self.kin.limits.T))
        self.rest = dict(zip(self.kin.full_names, rest.tolist(), strict=True))

    def groups(self, links: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            (links[:, : self.split].any(1), links[:, self.split : self.stop].any(1)), 1
        )


class _JointTrial:
    """Prepare one batch, retaining only snapshots unless replay was requested."""

    def __init__(
        self,
        validator: GraspValidator,
        poses: np.ndarray,
        commands: tuple[ArrayLike | torch.Tensor, ...],
        joint_names: Sequence[str],
        record_trajectory: bool,
    ) -> None:
        self.hand = validator._dex
        kin = self.hand.kin
        self.names = tuple(joint_names)
        if len(self.names) != len(kin.active_names) or set(self.names) != set(
            kin.active_names
        ):
            raise ValueError(
                "joint_names must cover the independent hand joints exactly once."
            )
        n = validator.sim.num_envs
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not 0 < len(poses) <= n:
            raise ValueError(
                "Expected one to num_envs object_from_tcp transforms [N,4,4]."
            )
        self.count = len(poses)
        # Duplicate the final candidate internally only; discard its padded trials.
        rows = np.minimum(np.arange(n), self.count - 1)
        self.poses = poses[rows]
        self.inputs = tuple(map(_array, commands))
        if any(q.shape != (self.count, len(self.names)) for q in self.inputs):
            raise ValueError("Expected [N,D] joint positions for every candidate.")
        ordered = np.stack(self.inputs)[
            ..., [self.names.index(j) for j in kin.active_names]
        ]
        full = kin.expand(ordered)
        native = validator.hand.joint_names
        self.full_ids = [native.index(j) for j in kin.full_names]
        self.active = [kin.full_names.index(j) for j in self.names]
        self.driven = validator.axes + [native.index(j) for j in self.names]
        targets = validator.opened.new_zeros((3, n, len(native)))
        targets[:, :, self.full_ids] = validator._tensor(full[:, rows])
        self.opened, self.contact, self.target = targets.unbind()
        self.record = record_trajectory
        self.approach = torch.zeros(n, device=targets.device, dtype=torch.bool)
        self.hand_support: dict[str, torch.Tensor] = {}
        self.frames: list[torch.Tensor] = []
        self.phases: list[str] = []
        self.endpoints: dict[str, int] = {}
        self.observations: list[torch.Tensor] = []

    def capture(
        self,
        phase: str,
        endpoint: bool,
        palm: torch.Tensor,
        obj: torch.Tensor,
        q: torch.Tensor,
        clearance: torch.Tensor,
        links: torch.Tensor,
        groups: torch.Tensor,
        support: torch.Tensor,
        hand_support: torch.Tensor,
    ) -> None:
        """Accumulate owned device observations before the next physics step."""
        if phase == "approach":
            self.approach |= links.any(1)
        if phase not in self.hand_support:
            self.hand_support[phase] = torch.zeros_like(hand_support)
        self.hand_support[phase] |= hand_support
        if not self.record and not endpoint:
            return
        if endpoint:
            self.endpoints[phase] = len(self.frames)
            self.observations.append(
                torch.column_stack(
                    (clearance, groups, links[:, self.hand.palm], support)
                )
            )
        self.phases.append(phase)
        self.frames.append(
            torch.cat(
                (
                    palm.flatten(1),
                    obj.flatten(1),
                    hand_support[:, None],
                    q[:, self.full_ids],
                ),
                dim=1,
            )
        )

    def finish(self, results: list[dict]) -> list[dict]:
        frames = torch.stack(self.frames, 1)[: self.count].cpu().numpy()
        observations = torch.stack(self.observations, 1)[: self.count].cpu().numpy()
        flags = torch.column_stack((self.approach, *self.hand_support.values()))[
            : self.count
        ].tolist()
        results = results[: self.count]
        for i, (result, row) in enumerate(zip(results, frames, strict=True)):
            approach, *contacts = flags[i]
            first_contact = next(
                (
                    phase
                    for phase, hit in zip(self.hand_support, contacts, strict=True)
                    if hit
                ),
                None,
            )
            result.update(
                approach_contact=approach,
                hand_support_contact=first_contact is not None,
                hand_support_stage=first_contact,
                joint_names=list(self.names),
                full_joint_names=list(self.hand.kin.full_names),
                object_from_tcp=self.poses[i].tolist(),
                pregrasp_qpos=self.inputs[0][i].tolist(),
                contact_qpos=self.inputs[1][i].tolist(),
                target_qpos=self.inputs[2][i].tolist(),
                measured={},
            )
            if not np.isfinite(row).all():
                result.update(status="missing", reason="nonfinite hand observations")
            if result["status"] == "missing":
                result.update(success=False, failure_stage="missing")
                continue
            if first_contact is not None:
                result.update(success=False, failure_stage="hand_support")
            palm = row[:, :16].reshape(-1, 4, 4)
            obj = row[:, 16:32].reshape(-1, 4, 4)
            hand_support = row[:, 32].astype(bool)
            full = row[:, 33:]
            active = full[:, self.active]
            for (phase, j), observation in zip(
                self.endpoints.items(), observations[i], strict=True
            ):
                clearance, left, right, palm_contact, support = observation
                rel = np.linalg.inv(obj[j]) @ palm[j]
                result["measured"][phase] = dict(
                    object_from_palm=rel.tolist(),
                    object_from_tcp=(rel @ self.hand.default_root_from_tcp).tolist(),
                    measured_qpos=active[j].tolist(),
                    measured_qpos_full=full[j].tolist(),
                    clearance_m=float(clearance),
                    group_contacts=[bool(left), bool(right)],
                    palm_contact=bool(palm_contact),
                    support_contact=bool(support),
                    hand_support_contact=bool(hand_support[j]),
                )
            if self.record:
                result["trajectory"] = dict(
                    phase=self.phases.copy(),
                    hand_support_contact=hand_support.tolist(),
                    world_from_palm=palm.tolist(),
                    world_from_object=obj.tolist(),
                    measured_qpos=active.tolist(),
                    measured_qpos_full=full.tolist(),
                )
        return results
