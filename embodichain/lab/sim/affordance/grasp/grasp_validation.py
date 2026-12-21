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

"""Independent parallel-jaw and dexterous grasp trials on batched physics arenas."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cached_property
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation
import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import RenderCfg, RigidObjectCfg
from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg
from embodichain.lab.sim.sensors import ContactSensorCfg, ArticulationContactFilterCfg
from embodichain.lab.sim.shapes import CubeCfg, PlaneCfg
from embodichain.lab.sim.utility._gripper_setup import (
    DT,
    _gripper_cfg,
    _gripper_scene_cfg,
    _stage,
)
from .config import DEFAULT_PRELOAD_RATIO
from ._dexterous import _DexterousHand, _JointTrial, _array

if TYPE_CHECKING:
    from dexsim.spawn import ArticulationDesc, ObjectDesc

    from embodichain.lab.sim.utility.gripper_geometry import GripperOpeningCalibration

__all__ = ["GraspValidator"]

_APPROACH_STEPS = 60
_CLOSE_STEPS = 40
_CONTACT_STEP = 32  # Reserve the last eight closing steps for preload.
_LIFT_STEPS = 80
_HOLD_STEPS = 300
_LEG_STEPS = 30

# Device trace layout, one sample per completed physics step.
_COM = slice(0, 3)
_ROTATION = slice(3, 12)
_CLEARANCE = 12
_PADS = slice(13, 15)
_SUPPORT = 15
_ACCEL = 16


def _rotation_shift_matrix(rotation_shift_deg: ArrayLike | None) -> np.ndarray | None:
    """Convert an optional arena-frame XYZ offset in degrees to a rotation."""
    if rotation_shift_deg is None:
        return None
    if isinstance(rotation_shift_deg, torch.Tensor):
        rotation_shift_deg = rotation_shift_deg.tolist()
    angles = np.asarray(rotation_shift_deg, dtype=object)
    if angles.shape != (3,) or any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
        for value in angles
    ):
        raise ValueError("rotation_shift_deg requires three finite angles in degrees")
    angles = angles.astype(float)
    if not np.isfinite(angles).all():
        raise ValueError("rotation_shift_deg requires three finite angles in degrees")
    if not angles.any():
        return None
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x**3 * (10 + x * (6 * x - 15))


def _grasp_contact_masks(
    data: dict[str, torch.Tensor], *, geometry_contacts: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return touching rows and arenas with incomplete contact observations."""
    impulse = data["impulse"]
    measured = data["impulse_valid"]
    evidence = measured & torch.isfinite(impulse)
    touching = evidence & (impulse > 0)
    if geometry_contacts:
        # DexUni can publish geometric VBD rows alongside measured impulses.
        distance = data["distance"]
        geometry = ~measured & torch.isfinite(distance)
        evidence |= geometry
        touching |= geometry & (distance <= 0)
    return data["is_valid"] & touching, (data["is_valid"] & ~evidence).any(1)


class GraspValidator:
    """Own a prepared hand, support and dynamic target for independent trials.

    For independent multi-finger hands use :meth:`for_dexterous_hand` followed
    by :meth:`validate_joint_targets`. The standard constructor and
    :meth:`validate` handle fixed or width-calibrated parallel jaws.

    See the repository's ``examples/toolkits/grasp_labeling/README.md`` for replay
    of a supplied TCP, offline labeling, evidence and planning-cache examples.

    Args:
        object_cfg: Dynamic target shared by the replicated arenas.
        gripper: Catalog ID or a configured standalone parallel-jaw hand.
        num_envs: Number of independent trial arenas.
        variant: Catalog variant for hands with multiple models, such as the
            left or right Tianji Marvin hand.
        gripper_urdf: Optional standalone URDF to mount using this hand's
            catalog calibration and joint controls.
        physics: GPU backend, either ``default`` or ``newton``. Default (PhysX)
            hard-couples every URDF mimic joint. Newton runs DexUni with
            two-way coupling between the hand and target.
        headless: Set to False to open a native window when the first grasp
            starts and watch arena 0 in real time.
        render_cfg: Optional renderer configuration, including for offscreen cameras.
        root_from_tcp: Optional 4×4 TCP pose in the native hand root, in metres.
            Candidate transforms refer to this TCP.
        stiffness: Optional position gain for the native gripper drives. The
            translation stage has its own gains and mimic joints follow the
            backend's coupling rules.
        damping: Optional velocity gain for the same gripper drives, in
            N·s/m for prismatic joints or N·m·s/rad for revolute joints.
        max_effort: Optional per-joint drive effort limit in newtons for
            prismatic joints or newton-metres for revolute joints.
        open_qpos: Optional open target used for trial reset and approach, by
            native joint name including mimic followers. Positions use metres
            for prismatic joints and radians for revolute joints.
        close_qpos: Optional fixed closing target in the same joint names and
            units. Width-based trials use the calibrated mechanical travel.
        rotation_shift_deg: Optional object rotation about the fixed arena X, Y
            and Z axes, in that order, in degrees. A rotated target starts with
            its lowest collision point on the support, then settles.
        close_wait_steps: Extra physics steps to hold the fully closed command
            at the grasp pose after the 40-step closing ramp and before lifting.
        enable_disturbance: After lifting, move 3 cm along arena +X and back,
            then 3 cm along +Y and back, before holding still.
        disturbance_leg_steps: Physics steps per outbound or return leg.
        hold_steps: Physics steps to observe retention after the lift and
            optional disturbance. The default observes three seconds.
        settle_on_init: Set to False when sampling placements by free fall before validation.
        physics_config: Optional native substeps and Newton solver settings for the trials.
        prepare_target_collision: Optional callback to configure the resolved target's
            collision geometry once before the scene creates its replicated arenas.
        prepare_hand_collision: Optional callback receiving the resolved hand and
            its pad link names before physics preparation.
        arena_collision_policy: DexSim collision-group policy for replicated arenas.
        use_plane_support: Use a static analytical plane at Z=0 for Newton
            tabletop contact. Its visible surface is four metres across.
    """

    _root_from_mount: torch.Tensor | None = None
    _dex: _DexterousHand | None = None

    @classmethod
    def for_dexterous_hand(
        cls,
        object_cfg: RigidObjectCfg,
        *,
        hand_urdf: str | Path,
        palm_link: str,
        joint_names: Sequence[str],
        palm_from_tcp: ArrayLike,
        palm_from_contact_frame: ArrayLike,
        contact_groups: Sequence[Sequence[str]],
        num_envs: int = 1,
        physics: str = "default",
        physics_config: dict[str, object] | None = None,
        newton_mimic_solref: tuple[float, float] | None = None,
        headless: bool = True,
        stiffness: float = 3.0,
        damping: float = 0.06,
        max_effort: float = 0.4,
        close_wait_steps: int = 20,
        friction: float = 0.8,
    ) -> GraspValidator:
        """Mount an independent hand on the validation translation stage.

        Args:
            object_cfg: Dynamic target with geometry and physical properties.
            hand_urdf: Standalone local hand description with collision geometry.
            palm_link: Palm frame fixed to the hand's mounting link.
            joint_names: Independent URDF joint names. Mimic joints stay passive.
            palm_from_tcp: TCP frame expressed in the palm, in metres.
            palm_from_contact_frame: Palm-local contact frame. Its positive
                Z axis gives the approach direction.
            contact_groups: Two disjoint, nonempty sets of link names. At
                disturbance and hold endpoints both groups must touch the target.
                The palm is monitored separately and may belong to one group.
            num_envs: Maximum candidates per trial batch.
            physics: Simulation backend, default or newton.
            physics_config: Optional substeps and solver overrides.
            newton_mimic_solref: Optional Newton mimic time constant and damping
                ratio matching the mounted hand. Omit to retain native defaults.
            headless: Disable the native viewer.
            stiffness: Position drive stiffness for independent joints.
            damping: Independent joint drive damping.
            max_effort: Drive force or torque limit.
            close_wait_steps: Steps at the final target before lifting.
            friction: Static and dynamic friction of hand links.

        Returns:
            A prepared validator for :meth:`validate_joint_targets`. Release
            its simulation with :meth:`close` after use.
        """
        hand = _DexterousHand(
            hand_urdf,
            palm_link,
            joint_names,
            palm_from_tcp,
            palm_from_contact_frame,
            contact_groups,
            stiffness,
            damping,
            max_effort,
            friction,
        )
        if newton_mimic_solref is not None:
            hand.robot.root_props = hand.robot.root_props.replace(
                newton_mimic_solref=newton_mimic_solref
            )
        return cls(
            object_cfg,
            hand,
            num_envs,
            physics=physics,
            physics_config=physics_config,
            headless=headless,
            close_wait_steps=close_wait_steps,
        )

    def validate_joint_targets(
        self,
        object_from_tcp: ArrayLike | torch.Tensor,
        *,
        pregrasp_qpos: ArrayLike | torch.Tensor,
        contact_qpos: ArrayLike | torch.Tensor,
        target_qpos: ArrayLike | torch.Tensor,
        joint_names: Sequence[str],
        record_trajectory: bool = False,
    ) -> list[dict]:
        """Validate independent hand commands and return measured stage states.

        Args:
            object_from_tcp: Object-relative TCP transforms (N, 4, 4), with
                1 <= N <= number of arenas. A partial batch returns N results.
            pregrasp_qpos: Active reset and approach positions (N, D).
            contact_qpos: Geometric contact positions (N, D), reached by the
                commanded trajectory after 32 of the 40 closing steps.
            target_qpos: Preloaded targets (N, D) maintained through the hold.
            joint_names: Active column order of all three tables. Positions
                use radians and metres. Followers are expanded from the URDF.
            record_trajectory: Retain poses and measured positions at every
                completed physics step for replay, in arena coordinates.

        Returns:
            One result per candidate. ``measured`` contains ``close``, ``lift``,
            ``disturbance`` and ``hold`` snapshots for complete trials. Each
            pairs the object-relative palm and TCP with ``measured_qpos``
            in input order and ``measured_qpos_full`` in ``full_joint_names``
            order. ``approach_contact`` is diagnostic. Lift requires 2 cm
            clearance, no support contact and at least one contacting group.
            Disturbance and hold additionally require both groups at each
            endpoint. Any hand link touching the support during the trial sets
            ``hand_support_contact`` and ``hand_support_stage`` (first phase).
            This disqualifies the grasp with ``failure_stage="hand_support"``,
            even when the target stays airborne. Snapshots and optional
            trajectory frames also report the instantaneous flag. Missing
            observations take precedence and disqualify the trial.
        """
        if self._dex is None:
            raise ValueError("Construct the validator with for_dexterous_hand().")
        batch = _JointTrial(
            self,
            _array(object_from_tcp),
            (pregrasp_qpos, contact_qpos, target_qpos),
            joint_names,
            record_trajectory,
        )
        results = self._validate_targets(batch.poses, None, joint_trial=batch)
        return batch.finish(results)

    def __init__(
        self,
        object_cfg: RigidObjectCfg,
        gripper: str | ParallelJawGripperCfg | _DexterousHand,
        num_envs: int = 1,
        *,
        variant: str | None = None,
        gripper_urdf: str | Path | None = None,
        physics: str = "default",
        headless: bool = True,
        render_cfg: RenderCfg | None = None,
        root_from_tcp: ArrayLike | None = None,
        stiffness: float | None = None,
        damping: float | None = None,
        max_effort: float | None = None,
        open_qpos: dict[str, float] | None = None,
        close_qpos: dict[str, float] | None = None,
        close_wait_steps: int = 0,
        rotation_shift_deg: ArrayLike | None = None,
        enable_disturbance: bool = True,
        disturbance_leg_steps: int = _LEG_STEPS,
        hold_steps: int = _HOLD_STEPS,
        settle_on_init: bool = True,
        physics_config: dict[str, object] | None = None,
        prepare_target_collision: (
            Callable[[ObjectDesc, RigidObjectCfg], None] | None
        ) = None,
        prepare_hand_collision: (
            Callable[[ArticulationDesc, Sequence[str]], None] | None
        ) = None,
        arena_collision_policy: Literal["isolated", "shared"] = "isolated",
        use_plane_support: bool = False,
    ) -> None:
        if use_plane_support and physics != "newton":
            raise ValueError("Static plane support requires Newton physics.")
        if type(disturbance_leg_steps) is not int or disturbance_leg_steps < 1:
            raise ValueError("disturbance_leg_steps must be a positive integer")
        if type(hold_steps) is not int or hold_steps < 1:
            raise ValueError("hold_steps must be a positive integer")
        self.disturbance_leg_steps = disturbance_leg_steps
        self.hold_steps = hold_steps
        self.sim = SimulationManager(
            _gripper_scene_cfg(
                num_envs,
                physics,
                headless,
                render_cfg,
                physics_config,
                arena_collision_policy=arena_collision_policy,
            )
        )
        self.temp = TemporaryDirectory()
        try:
            if type(close_wait_steps) is not int or close_wait_steps < 0:
                raise ValueError("close_wait_steps must be a nonnegative integer")
            self.close_wait_steps = close_wait_steps
            if type(enable_disturbance) is not bool:
                raise ValueError("enable_disturbance must be a boolean")
            self.enable_disturbance = enable_disturbance
            self._show_trials = not headless
            self._rotation = _rotation_shift_matrix(rotation_shift_deg)
            if object_cfg.env_variants:
                raise ValueError(
                    "Each validator batch requires a single target geometry"
                )
            self._dex = gripper if isinstance(gripper, _DexterousHand) else None
            cfg = (
                self._dex.robot
                if self._dex
                else _gripper_cfg(
                    gripper,
                    variant=variant,
                    gripper_urdf=gripper_urdf,
                    root_from_tcp=root_from_tcp,
                    stiffness=stiffness,
                    damping=damping,
                    max_effort=max_effort,
                )
            )
            root_from_mount = _stage(
                cfg,
                self.temp.name,
                physics,
                close_qpos,
                open_qpos=open_qpos,
                palm_link=self._dex.root_link if self._dex else None,
            )
            if not np.array_equal(root_from_mount, np.eye(4)):
                self._root_from_mount = self._tensor(root_from_mount)
            cfg.init_pos = [0.0, 0.0, 1.5]
            self.hand = self.sim.add_robot(cfg)
            links = self._dex.links if self._dex else cfg.pad_links
            if prepare_hand_collision is not None:
                scene = self.sim._spawn_scene
                scene.resolve_sources()
                hand_desc = next(
                    desc
                    for desc in scene.builder.scene_desc.articulations
                    if desc.name == cfg.uid
                )
                prepare_hand_collision(hand_desc, links)
            self.support = self.sim.add_rigid_object(
                RigidObjectCfg(
                    uid="support",
                    shape=(
                        PlaneCfg(size=(4.0, 4.0))
                        if use_plane_support
                        else CubeCfg(size=(4.0, 4.0, 0.1))
                    ),
                    init_pos=(0.0, 0.0, 0.0 if use_plane_support else -0.05),
                    # Direct GPU exposes an actor ID for a stationary kinematic support.
                    body_type="kinematic" if physics == "default" else "static",
                )
            )
            self.cfg = cfg
            object_cfg = object_cfg.copy()
            object_cfg.uid = "target"
            self.obj = self.sim.add_rigid_object(object_cfg)
            if prepare_target_collision is not None:
                descriptor = self.sim._spawn_scene.rigid_geometry_descriptor(
                    object_cfg.uid
                )
                prepare_target_collision(descriptor, self.obj.cfg)
            self.sensor = self.sim.add_sensor(
                ContactSensorCfg(
                    uid="contacts",
                    rigid_uid_list=[self.support.uid, object_cfg.uid],
                    articulation_cfg_list=[
                        ArticulationContactFilterCfg(
                            articulation_uid=cfg.uid,
                            # Check the entire hand against the support, even
                            # links outside the configured target contact groups.
                            link_name_list=[] if self._dex else list(links),
                        )
                    ],
                    filter_need_both_actor=True,
                    max_contacts_per_env=256,
                )
            )
            self.sim.prepare()
            if self._dex:
                # A zero joint reset can violate URDF mimic offsets during
                # object settling, before the first trial has even started.
                rest = self._tensor(
                    [self._dex.rest.get(name, 0.0) for name in self.hand.joint_names]
                )
                self.hand.set_state(
                    qpos=rest.expand(num_envs, -1).contiguous(), clear_dynamics=True
                )
            self._read_geometry()
            if self._rotation is not None:
                self._place_rotated_target(self._rotation)
            if settle_on_init:
                self.initial = self._settled_pose()
                self._bind_trial(physics)
            else:
                self.initial = None
                self._bind_trial(physics, require_support=False)
        except BaseException:
            self.close()
            raise

    def _measure_settling(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.sim.update(step=100)
        current = self.obj.get_local_pose(to_matrix=True)
        for _ in range(8):
            reference = current.clone()
            settled = torch.ones(len(current), dtype=torch.bool, device=self.sim.device)
            for _ in range(5):
                self.sim.update(step=10)
                current = self.obj.get_local_pose(to_matrix=True)
                displacement = torch.linalg.vector_norm(
                    current[:, :3, 3] - reference[:, :3, 3], dim=1
                )
                cosine = (
                    (current[:, :3, :3] * reference[:, :3, :3]).sum((1, 2)) - 1
                ) * 0.5
                settled &= (displacement <= 0.001) & (cosine >= np.cos(0.005))
            if settled.all().item():
                break
        return current, settled

    def _read_geometry(self):
        if self.obj.is_non_dynamic:
            raise ValueError("Grasp target must be dynamic")
        self.shapes = [
            replace(
                shape,
                local_pose=self._tensor(shape.local_pose),
                half_extents=(
                    None
                    if shape.half_extents is None
                    else self._tensor(shape.half_extents)
                ),
                vertices=(
                    None if shape.vertices is None else self._tensor(shape.vertices)
                ),
            )
            for shape in self.obj.get_collision_shapes(env_id=0)
        ]
        if not self.shapes:
            raise ValueError("Target has no collision geometry")

    def _bind_trial(self, physics, *, require_support=True):
        self.com = self.obj.body_data.com_pose[0, :3].clone()
        cfg = self.cfg
        frames = self._dex or cfg
        self.root_tcp = self._tensor(frames.default_root_from_tcp)
        self.root_contact = self._tensor(frames.root_from_contact_frame)
        links = self._dex.links if self._dex else cfg.pad_links
        self.pad_ids = self.sensor.get_actor_ids(cfg.uid, list(links))
        self.target_id = self.sensor.get_actor_ids(self.obj.uid)
        self.support_id = self.sensor.get_actor_ids(self.support.uid)
        opened = self._dex.rest if self._dex else cfg.joint_commands["open"]
        closed = self._dex.rest if self._dex else cfg.joint_commands["grasp"]
        self.opened = self._tensor([opened.get(j, 0.0) for j in self.hand.joint_names])
        self.closed = self._tensor([closed.get(j, 0.0) for j in self.hand.joint_names])
        self.axes = [self.hand.joint_names.index(f"stage_{i}") for i in range(3)]
        self._geometry_contacts = physics == "newton"
        if not self._geometry_contacts and not self.sensor.contact_capabilities.impulse:
            raise ValueError("Grasp validation requires measured contact impulses")
        if require_support and not self._on_support().all().item():
            raise ValueError(
                "Each target must settle on the support without hand contact"
            )

    def _on_support(self):
        fingers, support, lost = self._contacts()
        return support & ~lost & ~fingers.any(1)

    def _tensor(self, value: object) -> torch.Tensor:
        return torch.as_tensor(value, device=self.sim.device, dtype=torch.float32)

    def _place_rotated_target(self, rotation: np.ndarray) -> None:
        """Rotate each native root in arena axes and rest it on the support."""
        pose = self.obj.get_local_pose(to_matrix=True).clone()
        pose[:, :3, :3] = pose.new_tensor(rotation) @ pose[:, :3, :3]
        pose[:, 2, 3] -= self._clearance(pose)
        # Discard contacts from the source orientation before placing it on edge.
        separated = pose.clone()
        separated[:, 2, 3] += 0.5
        self.obj.set_local_pose(separated)
        self.sim.update(step=2)
        self._reset_target(pose)

    def _reset_target(self, pose):
        self.obj.set_local_pose(pose)
        zero = torch.zeros_like(pose[:, :3, 3])
        self.obj.set_velocity(zero, zero)

    def _settled_pose(self) -> torch.Tensor:
        """Wait up to five simulated seconds for every arena to remain still for 0.5 s."""
        current, settled = self._measure_settling()
        if not settled.all().item():
            raise ValueError("Target did not settle within 5 simulated seconds")
        return current.clone() if self._dex else current[0].clone()

    def _clearance(self, pose):
        heights = []
        for shape in self.shapes:
            transform = pose @ shape.local_pose
            z = transform[:, 2, :3]
            kind = shape.shape_type.name.upper()
            if kind == "BOX":
                depth = (z.abs() * shape.half_extents).sum(-1)
            elif kind == "SPHERE":
                depth = shape.radius
            elif kind == "CAPSULE":
                depth = shape.radius + shape.half_height * z[:, 2].abs()
            elif shape.vertices is not None and len(shape.vertices):
                depth = -(z @ shape.vertices.T).amin(-1)
            else:
                raise ValueError(f"Unsupported physical clearance geometry {kind}")
            heights.append(transform[:, 2, 3] - depth)
        return torch.stack(heights).amin(0)

    def _contacts(self):
        fingers, support_rows, lost, _ = self._contact_rows()
        return fingers, support_rows.any(1), lost

    def _contact_rows(self):
        self.sensor.update()
        data = self.sensor.get_data()
        a, b = data["user_ids"].unbind(-1)
        paired = torch.where(
            a == self.target_id, b, torch.where(b == self.target_id, a, -1)
        )
        valid, missing = _grasp_contact_masks(
            data, geometry_contacts=self._geometry_contacts
        )
        fingers = (
            (paired[:, :, None] == self.pad_ids[:, None, :]) & valid[:, :, None]
        ).any(1)
        supported = (paired == self.support_id) & valid
        hand_support = None
        if self._dex is not None:
            # The query requires both actors to belong to the hand, target or
            # support. Every remaining support pair therefore involves the hand.
            on_support = (a == self.support_id) | (b == self.support_id)
            hand_support = (valid & on_support & ~supported).any(1)
        lost = self.sensor.get_latest_contact_loss_mask() | missing
        return fingers, supported, lost, hand_support

    def _park_hand(self) -> None:
        n = self.sim.num_envs
        pose = torch.eye(4, device=self.sim.device).repeat(n, 1, 1)
        pose[:, 2, 3] = 1.5
        self.hand.set_local_pose(pose)
        opened = self.opened.expand(n, -1).contiguous()
        self.hand.set_qpos(opened, target=False)
        self.hand.set_qvel(torch.zeros_like(opened), target=False)
        self.hand.set_qpos(opened)
        self.sensor.reset()

    def drop_objects(
        self,
        rotations: np.ndarray,
        height_m: float,
        *,
        return_support_centers: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Release randomly oriented targets with zero velocities over the table.

        Args:
            rotations: Object-to-arena rotations of shape (B, 3, 3), with
                one to `sim.num_envs` rows.
            height_m: Initial height of the lowest collision point above the table.
            return_support_centers: Also return the centroid of observed table contacts,
                expressed in each settled object's local frame.

        Returns:
            CPU tensor of arena-from-object poses (K, 4, 4) for the K targets
            that settled on the table with valid support and no hand contact.
            With ``return_support_centers``, return the poses and K matching XYZ centroids.
        """
        n = self.sim.num_envs
        rotations = np.asarray(rotations)
        if (
            rotations.ndim != 3
            or rotations.shape[1:] != (3, 3)
            or not 0 < len(rotations) <= n
            or not (
                np.allclose(
                    rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4
                )
                and np.allclose(np.linalg.det(rotations), 1, atol=1e-4)
            )
        ):
            raise ValueError("Expected one proper rotation per arena")
        if not np.isfinite(height_m) or height_m <= 0:
            raise ValueError("Drop height must be finite and positive")
        self.initial = None
        self._park_hand()
        pose = torch.eye(4, device=self.sim.device).repeat(n, 1, 1)
        count = len(rotations)
        pose[:count, :3, :3] = self._tensor(rotations)
        pose[count:, :3, :3] = pose[count - 1, :3, :3].clone()
        pose[:, 2, 3] = height_m - self._clearance(pose)
        self._reset_target(pose)
        current, settled = self._measure_settling()
        fingers, support_rows, lost, _ = self._contact_rows()
        valid = (settled & support_rows.any(1) & ~lost & ~fingers.any(1))[:count]
        if not return_support_centers:
            return current[:count][valid].detach().cpu()
        points = self.sensor.get_data()["position"][:count]
        support = support_rows[:count]
        valid &= ~(support & ~points.isfinite().all(-1)).any(1)
        center = torch.where(support[..., None], points, 0).sum(1) / support.sum(
            1, keepdim=True
        ).clamp_min(1)
        poses = current[:count][valid]
        centers = (
            poses[:, :3, :3].mT @ (center[valid] - poses[:, :3, 3]).unsqueeze(-1)
        ).squeeze(-1)
        return poses.detach().cpu(), centers.detach().cpu()

    def restore_placement(self, object_pose: torch.Tensor) -> None:
        """Restore recorded resting placements before a batch of trials.

        Args:
            object_pose: One (4, 4) arena-from-object transform to broadcast, or
                (num_envs, 4, 4) transforms in execution row order.

        Raises:
            ValueError: The transform is invalid or resting contact cannot be restored.
        """
        frozen = self._tensor(object_pose)
        n = self.sim.num_envs
        if frozen.shape not in ((4, 4), (n, 4, 4)):
            raise ValueError("Expected one resting transform or one per arena")
        rotations = frozen[..., :3, :3]
        if not (
            torch.isfinite(frozen).all()
            and torch.allclose(
                frozen[..., 3, :],
                frozen.new_tensor([0, 0, 0, 1]).expand_as(frozen[..., 3, :]),
                atol=1e-7,
                rtol=0,
            )
            and torch.allclose(
                rotations.mT @ rotations,
                torch.eye(3, device=frozen.device).expand_as(rotations),
                atol=1e-6,
                rtol=0,
            )
            and torch.allclose(
                torch.linalg.det(rotations),
                torch.ones_like(frozen[..., 0, 0]),
                atol=1e-6,
                rtol=0,
            )
        ):
            raise ValueError("Resting placements must be proper rigid transforms")
        self.initial = None
        self._park_hand()
        pose = frozen.expand(self.sim.num_envs, -1, -1).contiguous()
        separated = pose.clone()
        separated[:, 2, 3] += 0.1
        self._reset_target(separated)
        self.sim.update(step=2)
        self._reset_target(pose)
        # The drop already established stability. Publish fresh contacts at the
        # frozen pose before starting each trial, without a second free fall.
        self.sim.update(step=1)
        if not self._on_support().all().item():
            raise ValueError("Restored placement lacks target/support contact")
        self._reset_target(pose)
        self.initial = frozen.clone()

    def close(self) -> None:
        """Release physics resources and the temporary mounting URDF."""
        self.sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()
        self.temp.cleanup()

    @cached_property
    def calibration(self) -> GripperOpeningCalibration:
        """Bind the shared gripper calibration on the first width query."""
        if self._dex is not None:
            raise ValueError("Opening calibration is only defined for parallel jaws.")
        from embodichain.lab.sim.utility.gripper_geometry import (
            calibrate_gripper_opening,
        )

        return calibrate_gripper_opening(self.hand, self.cfg)

    def validate(
        self,
        poses: np.ndarray,
        *,
        open_length: ArrayLike | torch.Tensor | None = None,
        preload_ratio: float = DEFAULT_PRELOAD_RATIO,
        poses_are_corrected: bool = False,
        after_substep: Callable[[float], None] | None = None,
    ) -> list[dict]:
        """Execute one continuous grasp trajectory per arena.

        Args:
            poses: One nominal object-from-TCP transform per arena, shape (N, 4, 4).
                With widths, a single turning finger is centered about the
                contact point at first contact, before applying preload.
            open_length: Antipodal contact distances in metres, shape (N,).
                Omit for the configured fixed closing command. Out-of-travel
                widths are rejected before moving the hand.
            preload_ratio: Fraction of the physical open gap subtracted once
                from each contact distance, clipped to the calibrated travel.
            poses_are_corrected: Set when replaying stored, physically tested
                TCPs or proposals already multiplied by the opening offset.
            after_substep: Optional observer receiving the physics interval in seconds
                after each step of the trial. See :meth:`SimulationManager.update`.

        Returns:
            One result per pose. `close_left_contact` and `close_right_contact`
            record target contact with the two configured pads in order on the
            final step before lifting. `lift_success` records the airborne
            grasp at the end of lift. Unavailable stage evidence is None.
            Disturbance and hold windows describe the phases reached after lift.
            Retention is evaluated at the configured hold endpoint. The
            0.5, 1 and 3 second checkpoints are None when beyond that endpoint.
        """
        if self._dex is not None:
            raise ValueError("Use validate_joint_targets() for dexterous hands.")
        targets = None
        if open_length is not None:
            widths = self._tensor(open_length)
            if widths.shape != (self.sim.num_envs,):
                raise ValueError("Expected one open_length per arena.")
            targets, _, valid = self.calibration.solve(widths, preload_ratio)
            if not valid.all():
                raise ValueError("open_length outside the calibrated gripping range.")
            if not poses_are_corrected and self.calibration.is_hinged:
                if np.shape(poses) != (len(widths), 4, 4):
                    raise ValueError("One object_from_tcp pose per arena required")
                poses = (
                    np.asarray(poses)
                    @ self.calibration.tcp_offsets(widths).cpu().numpy()
                )
        return self._validate_targets(poses, targets, after_substep=after_substep)

    def _validate_targets(
        self,
        poses: np.ndarray,
        close_qpos: torch.Tensor | None,
        *,
        joint_trial: _JointTrial | None = None,
        after_substep: Callable[[float], None] | None = None,
    ) -> list[dict]:
        """Execute already resolved native-joint rows, keeping stage motion separate."""
        if self.initial is None:
            raise ValueError("Restore a settled object placement before validation")
        poses = np.asarray(poses)
        n = self.sim.num_envs
        if poses.shape != (n, 4, 4):
            raise ValueError("One object_from_tcp pose per arena required")
        rotations = poses[:, :3, :3]
        if not (
            np.isfinite(poses).all()
            and np.allclose(poses[:, 3], [0, 0, 0, 1])
            and np.allclose(
                rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4
            )
            and np.allclose(np.linalg.det(rotations), 1, atol=1e-4)
        ):
            raise ValueError("Candidates must be proper rigid transforms")
        closed = self.closed
        if close_qpos is not None:
            names = self.cfg.control_parts["eef"]
            if close_qpos.shape != (n, len(names)):
                raise ValueError("Expected one native hand command per arena.")
            # The native hand order need not match the staged articulation.
            columns = [self.hand.joint_names.index(name) for name in names]
            closed = self.opened.expand(n, -1).clone()
            closed[:, columns] = self._tensor(close_qpos)
        placements = self.initial.expand(n, -1, -1).contiguous()
        goal = placements @ self._tensor(poses) @ torch.linalg.inv(self.root_tcp)
        axis = (goal @ self.root_contact)[:, :3, 2]
        base = goal.clone()
        base[:, :3, 3] -= 0.08 * axis
        # The translation stage moves the URDF mount; the calibrated hand root
        # may sit beyond a fixed translated or rotated adapter.
        if self._root_from_mount is not None:
            base = base @ self._root_from_mount
        self.hand.set_local_pose(base)
        opened = self.opened.expand(n, -1).contiguous()
        if joint_trial is None:
            self.hand.set_qpos(opened, target=False)
            self.hand.set_qvel(torch.zeros_like(opened), target=False)
            self.hand.set_qpos(opened)
        else:
            opened, closed = joint_trial.opened, joint_trial.target
            self.hand.set_state(qpos=opened, clear_dynamics=True)
        self.obj.set_local_pose(placements)
        zero = torch.zeros_like(axis)
        self.obj.set_velocity(zero, zero)
        self.sensor.reset()
        if self._show_trials and self.sim.viewer is None:
            if not self.sim.open_viewer():
                raise RuntimeError("Could not open the native grasp validation window")
            target = (placements[0, :3, 3] + self.sim.arena_offsets[0]).cpu().numpy()
            target = target + [0, 0, 0.05]  # Frame both the pickup and the lift.
            eye = target + [0.36, -0.42, 0.25]
            self.sim.viewer.set_look_at(eye.tolist(), target.tolist(), [0, 0, 1])
        up = self._tensor([0, 0, 0.1])
        history = []
        unavailable = torch.zeros(n, device=axis.device, dtype=torch.bool)
        lift_start = _APPROACH_STEPS + _CLOSE_STEPS + self.close_wait_steps
        lift_end = lift_start + _LIFT_STEPS
        leg_steps = self.disturbance_leg_steps
        disturbance_end = lift_end + (4 * leg_steps if self.enable_disturbance else 0)
        end = disturbance_end + self.hold_steps
        phase_ends = {
            "approach": _APPROACH_STEPS,
            "close": lift_start,
            "lift": lift_end,
            "disturbance": disturbance_end,
            "hold": end,
        }
        root_link = (self._dex or self.cfg).root_link
        deadline = time.monotonic() if self._show_trials else None
        previous = velocity = None
        for step in range(1, end + 1):
            if deadline is not None:
                if not self.sim.is_viewer_open:
                    raise KeyboardInterrupt("Grasp validation window closed")
                delay = deadline - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                deadline = time.monotonic() + DT
            position = 0.08 * axis * _smooth(step / _APPROACH_STEPS) + up * _smooth(
                (step - lift_start) / _LIFT_STEPS
            )
            if lift_end < step <= disturbance_end:
                leg, tick = divmod(step - lift_end - 1, leg_steps)
                progress = _smooth((tick + 1) / leg_steps)
                # Each arena follows the same out-and-back in world X, then Y.
                position[:, leg // 2] += 0.03 * (1 - progress if leg % 2 else progress)
            elapsed = step - _APPROACH_STEPS
            if joint_trial is None:
                q = torch.lerp(opened, closed, _smooth(elapsed / _CLOSE_STEPS))
            elif elapsed <= _CONTACT_STEP:
                q = torch.lerp(
                    opened, joint_trial.contact, _smooth(elapsed / _CONTACT_STEP)
                )
            else:
                q = torch.lerp(
                    joint_trial.contact,
                    closed,
                    _smooth((elapsed - _CONTACT_STEP) / (_CLOSE_STEPS - _CONTACT_STEP)),
                )
            q[:, self.axes] = (base[:, :3, :3].mT @ position.unsqueeze(-1)).squeeze(-1)
            if joint_trial is None:
                self.hand.set_qpos(q)
            else:
                self.hand.set_qpos(
                    q[:, joint_trial.driven], joint_ids=joint_trial.driven
                )
            self.sim.update(step=1, after_substep=after_substep)
            if joint_trial is None:
                if step == lift_start:
                    close_pads, _, close_lost = self._contacts()
                if step < lift_end - 1:
                    continue
            palm = self.hand.get_link_pose(root_link, to_matrix=True)
            pose = self.obj.get_local_pose(to_matrix=True)
            clearance = self._clearance(pose)
            if joint_trial is not None:
                links, support_rows, lost, hand_support = self._contact_rows()
                support = support_rows.any(1)
                fingers = joint_trial.hand.groups(links)
                measured = self.hand.get_qpos()
                lost = (
                    lost | ~torch.isfinite(measured).all(1) | ~torch.isfinite(clearance)
                )
                lost |= ~torch.isfinite(palm).all((1, 2)) | ~torch.isfinite(pose).all(
                    (1, 2)
                )
                unavailable |= lost
                phase = next(name for name, last in phase_ends.items() if step <= last)
                joint_trial.capture(
                    phase,
                    step == phase_ends[phase] and phase != "approach",
                    palm,
                    pose,
                    measured,
                    clearance,
                    links,
                    fingers,
                    support,
                    hand_support,
                )
                if step == lift_start:
                    close_pads, close_lost = fingers, lost
                if step < lift_end - 1:
                    continue
            tcp = palm @ self.root_tcp
            rel = tcp[:, :3, :3].mT @ pose[:, :3, :3]
            center = (pose[:, :3, :3] @ self.com) + pose[:, :3, 3]
            p = (tcp[:, :3, :3].mT @ (center - tcp[:, :3, 3]).unsqueeze(-1)).squeeze(-1)
            v = zero if previous is None else (tcp[:, :3, 3] - previous) / DT
            acc = zero if velocity is None else (v - velocity) / DT
            previous, velocity = tcp[:, :3, 3].clone(), v
            if step < lift_end:
                continue
            if joint_trial is None:
                fingers, support, lost = self._contacts()
            if step == lift_end:
                lift_lost = lost
            unavailable |= lost
            if step == disturbance_end:
                # Include the shared last disturbance / first hold observation.
                disturbance_lost = unavailable.clone()
            history.append(
                torch.cat(
                    [
                        p,
                        rel.flatten(1),
                        clearance[:, None],
                        fingers,
                        support[:, None],
                        acc,
                    ],
                    dim=1,
                )
            )
        samples = torch.stack(history).transpose(0, 1).cpu().numpy()
        evidence = torch.column_stack(
            (close_pads, close_lost, lift_lost, disturbance_lost, unavailable)
        )
        return [
            _result(
                row,
                self.enable_disturbance,
                bad,
                disturbance_leg_steps=leg_steps,
                hold_steps=self.hold_steps,
                close_contacts=(None, None) if close_lost else (left, right),
                lift_lost=lift_lost,
                disturbance_lost=disturbance_lost,
            )
            for row, (left, right, close_lost, lift_lost, disturbance_lost, bad) in zip(
                samples, evidence.tolist()
            )
        ]


def _window(row):
    p, rot = row[:, _COM], row[:, _ROTATION].reshape(-1, 3, 3)
    cosine = ((rot * rot[0]).sum(axis=(1, 2)) - 1) / 2
    pads = row[:, _PADS].astype(bool)
    held = pads.any(1) & (row[:, _SUPPORT] == 0)
    entered = bool(held[0] and row[0, _CLEARANCE] >= 0.02)
    retained = (row[:, _CLEARANCE] >= 0.02) & held
    failed = np.flatnonzero(~held)
    end = int(failed[0]) + 1 if len(failed) else len(row)
    p, cosine = p[:end], cosine[:end]
    return dict(
        success=bool(retained.all() and pads[-1].all()),
        entered=entered,
        drop_s=float(failed[0] * DT) if entered and len(failed) else None,
        censored=bool(entered and not len(failed)),
        duration_s=(len(row) - 1) * DT,
        slip_mm=float(np.linalg.norm(p - p[0], axis=1).max() * 1000),
        rotation_deg=float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).max()),
        bilateral_fraction=float(pads.all(1).mean()),
    )


def _result(
    row,
    enable_disturbance,
    bad,
    *,
    disturbance_leg_steps=_LEG_STEPS,
    hold_steps=_HOLD_STEPS,
    close_contacts=(None, None),
    lift_lost=False,
    disturbance_lost=None,
):
    hold_start = 4 * disturbance_leg_steps if enable_disturbance else 0
    lifted = None
    if (
        len(row)
        and not lift_lost
        and np.isfinite(row[0, _CLEARANCE : _SUPPORT + 1]).all()
    ):
        lifted = bool(
            row[0, _CLEARANCE] >= 0.02 and row[0, _PADS].any() and not row[0, _SUPPORT]
        )
    stages = {
        "close_left_contact": close_contacts[0],
        "close_right_contact": close_contacts[1],
        "lift_success": lifted,
    }
    if bad or len(row) != hold_start + hold_steps + 1 or not np.isfinite(row).all():
        # A later loss during hold leaves a fully observed disturbance usable.
        if enable_disturbance and lifted:
            shake = row[: hold_start + 1]
            lost = bad if disturbance_lost is None else disturbance_lost
            if not lost and len(shake) == hold_start + 1 and np.isfinite(shake).all():
                stages["disturbance"] = _window(shake)
        return dict(stages, status="missing", reason="incomplete physics observations")
    hold_trace = row[hold_start:]
    disturbance = None
    hold = None
    if not lifted:
        failure_stage = "lift"
    else:
        if enable_disturbance:
            disturbance = _window(row[: hold_start + 1])
        if disturbance is not None and not disturbance["success"]:
            failure_stage = "disturbance"
        else:
            hold = _window(hold_trace)
            failure_stage = None if hold["success"] else "hold"
    cutoffs = {}
    for seconds in (0.5, 1.0, 3.0):
        steps = round(seconds / DT)
        if steps > hold_steps:
            cutoffs[str(seconds)] = None
        elif steps < hold_steps:
            cutoffs[str(seconds)] = (
                hold is not None and _window(hold_trace[: steps + 1])["success"]
            )
    cutoffs[str(round(hold_steps * DT, 9))] = hold is not None and hold["success"]
    peak_acceleration = peak_axis_acceleration = None
    if enable_disturbance:
        acceleration = row[1 : hold_start + 1, _ACCEL:]
        peak_acceleration = float(np.linalg.norm(acceleration, axis=1).max())
        axis_change = 2 * disturbance_leg_steps
        peak_axis_acceleration = float(
            max(
                np.abs(acceleration[:axis_change, 0]).max(),
                np.abs(acceleration[axis_change:, 1]).max(),
            )
        )
    return dict(
        stages,
        status="ok",
        success=failure_stage is None,
        failure_stage=failure_stage,
        hold=hold,
        retention=cutoffs,
        disturbance=disturbance,
        peak_acceleration_m_s2=peak_acceleration,
        peak_axis_acceleration_m_s2=peak_axis_acceleration,
    )
