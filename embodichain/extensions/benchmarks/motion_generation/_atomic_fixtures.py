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

"""Robot, grasp and mesh fixtures owned by installed Atomic benchmarks.

Keep fixture construction independent of the optional examples data tree.
The calibrations and defaults preserve the benchmark's original sample scenes.
"""

from __future__ import annotations

from embodichain.lab.sim.utility.gripper_geometry import grasp_generator_parameters

from pathlib import Path

from embodichain.robot_registry import resolve_gripper_defaults
from embodichain.lab.sim.utility.gripper_geometry import (
    build_gripper_collision_geometry,
)

import math
from collections.abc import Sequence
from typing import Any, Literal, TYPE_CHECKING

import numpy as np
import torch

from embodichain.data import get_data_path
from embodichain.lab.sim.atomic_skills import AntipodalAffordance, ObjectSemantics
from embodichain.lab.sim.cfg import (
    RobotCfg,
    JointDrivePropertiesCfg,
    LinkPhysicsOverrideCfg,
    MimicComplianceCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    URDFCfg,
)
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.robots import build_dual_arm_cfg
from embodichain.lab.sim.motion.solvers import FEPSolverCfg, PytorchSolverCfg
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
from embodichain.utils import configclass
from embodichain.toolkits.graspkit import ParallelJawGraspPoseGenerator
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGenerator,
    AntipodalGraspPoseGeneratorCfg,
    GraspAnnotationCfg,
    FixedGripperCollisionGeometry,
    ParallelJawGraspCollisionCfg,
)
from embodichain.extensions.robots import FrankaPandaCfg, URRobotCfg

from ._tcp_presets import ToolPoint, sample_tool_tcp

if TYPE_CHECKING:
    import pytorch_kinematics as pk
    from embodichain.toolkits.graspkit.pg_grasp.contact_fit import SampledHandGeometry

__all__ = [
    "DUAL_UR5_INIT_POS",
    "DUAL_UR5_INIT_ROT",
    "create_antipodal_semantics",
    "create_parallel_jaw_grasp_pose_generator",
    "create_ur5_gripper_robot_cfg",
    "create_dual_tutorial_robot_cfg",
    "get_local_vertices",
    "compute_local_bounds",
    "compute_world_bounds",
    "transform_points",
    "normalize_vector",
    "rotate_pose_about_world_z",
]

GRIPPER_URDF_PATH = "DH_PGI_140_80/DH_PGI_140_80.urdf"


GRIPPER_HAND_JOINT_PATTERN = "gripper_finger1_joint_1"


ROBOTIQ_2F_140_URDF_PATH = "Robotiq/robotiq_arg2f_140/robotiq_arg2f_140.urdf"


ROBOTIQ_HAND_JOINT_PATTERN = r".*(?:finger|knuckle)_joint"

_ROBOTIQ_HAND_JOINTS = (
    "finger_joint",
    "left_inner_knuckle_joint",
    "left_inner_finger_joint",
    "right_outer_knuckle_joint",
    "right_inner_knuckle_joint",
    "right_inner_finger_joint",
)

# Robotiq closing torque. A rigid mimic transmits linkage constraint loads to
# the hand root in proportion to grip force; 40 N*m deflected the wrist.
_ROBOTIQ_MAX_EFFORT = 5.0


_UR_TUTORIAL_QPOS_LIMITS: tuple[tuple[float, float], ...] = tuple(
    (-2.0 * math.pi, 2.0 * math.pi) for _ in range(6)
)


TUTORIAL_PARALLEL_JAW_MODEL = {
    "model_id": "dh_pgi_140_80",
    "catalog_id": "DHPGI14080",
    "min_opening_width": 0.003,
    "max_opening_width": 0.100,
}


_FRANKA_TUTORIAL_BASE_ROTATION = (0.0, 0.0, 180.0)


TutorialRobot = Literal["ur5", "franka", "ur10"]


TUTORIAL_ROBOTS: tuple[TutorialRobot, ...] = (
    "ur5",
    "franka",
    "ur10",
)


def create_antipodal_semantics(
    obj: RigidObject,
    *,
    label: str,
) -> ObjectSemantics:
    """Describe a rigid object using target-local antipodal geometry.

    Args:
        obj: Rigid object that will be grasped.
        label: Human-readable object category.
    Returns:
        Object semantics with mesh data stored only on its affordance.
    """
    vertices = obj.get_vertices(env_ids=[0], scale=True)[0]
    triangles = obj.get_triangles(env_ids=[0])[0]
    return ObjectSemantics(
        label=label,
        geometry={},
        affordance=AntipodalAffordance(
            mesh_vertices=vertices,
            mesh_triangles=triangles,
            validation_attrs=obj.cfg.attrs.to_dict(),
        ),
        entity_id=obj.uid,
    )


def create_parallel_jaw_grasp_pose_generator(
    *,
    n_sample: int,
    force_refresh: bool,
    max_candidates: int = 50,
    approach_alignment_angle: float | None = None,
    gripper_data: dict[str, object] | None = None,
    root_from_tcp: Sequence[Sequence[float]] | None = None,
    grasp_depth_offset_m: float = 0.0,
    ray_deviation_angle: float | None = None,
    closing_geometry: SampledHandGeometry | None = None,
    closing_ground_height_m: float | None = None,
    closing_ground_clearance_m: float = 0.0,
) -> ParallelJawGraspPoseGenerator:
    """Create a standalone generator for the sample's mounted gripper.

    Args:
        n_sample: Number of antipodal contact-pair samples.
        force_refresh: Whether to regenerate cached object annotations.
        max_candidates: Maximum ranked grasp candidates returned per object.
        approach_alignment_angle: Optional hard contact-Z angle before
            candidate deduplication and ranking; proposal cones are unchanged.
        gripper_data: Explicit fixture geometry; omission uses the PGI sample.
        root_from_tcp: Actual fixture TCP relative to the hand root, when it
            differs from the model's default calibration.
        grasp_depth_offset_m: Move the physical contact centre toward the hand
            by this distance along canonical approach Z. Collision surfaces and
            output poses are rebuilt in that contact frame before sampling.
        ray_deviation_angle: Maximum antipodal ray deviation from the sampled
            surface normal in radians; ``None`` keeps the generator default.
        closing_geometry: Optional model stroke in the canonical contact frame.
        closing_ground_height_m: Explicit world ground plane for that stroke.
        closing_ground_clearance_m: Minimum floor clearance through each
            physically validated contact gap.

    Returns:
        A generator with actual open hand collision surfaces and runtime TCP
        poses. Finite surface checks do not establish continuous mesh or path
        collision freedom.

    Raises:
        ValueError: If ``grasp_depth_offset_m`` is not finite.
    """
    if isinstance(grasp_depth_offset_m, bool) or not math.isfinite(
        grasp_depth_offset_m
    ):
        raise ValueError("grasp_depth_offset_m must be finite.")
    if (closing_geometry is None) != (closing_ground_height_m is None):
        raise ValueError("Closing floor qualification needs geometry and a plane.")
    model = TUTORIAL_PARALLEL_JAW_MODEL if gripper_data is None else gripper_data
    hand = (
        model
        if "fpath" in model
        else resolve_gripper_defaults(model["catalog_id"]) | model
    )
    geometry = build_gripper_collision_geometry(
        hand,
        point_spacing=0.012,
        root_from_tcp=None if root_from_tcp is None else np.asarray(root_from_tcp),
    )
    if grasp_depth_offset_m != 0.0:
        # A TCP calibration alone preserves physical contact geometry. Rebase
        # the complete hand surfaces as well, so depth changes are checked by
        # the sampler rather than applied after collision qualification.
        source = geometry.provenance
        contact_shift = np.eye(4)
        contact_shift[2, 3] = grasp_depth_offset_m
        shifted = FixedGripperCollisionGeometry.from_urdf(
            source["urdf_path"],
            root_link=source["root_link"],
            tcp_link=source["tcp_link"],
            collision_links=tuple(
                dict.fromkeys(part["link"] for part in source["parts"])
            ),
            joint_positions=source["joint_positions"],
            grasp_from_tcp=contact_shift @ np.asarray(source["grasp_from_tcp"]),
            point_spacing=source["point_spacing_m"],
            link_from_tcp=np.asarray(source["link_from_tcp"]),
            mesh_paths=source["mesh_paths"],
        )
        geometry = FixedGripperCollisionGeometry(
            shifted.points,
            {
                **source,
                **shifted.provenance,
                "root_from_contact_frame": (
                    np.asarray(source["root_from_contact_frame"])
                    @ np.linalg.inv(contact_shift)
                ).tolist(),
                "grasp_depth_offset_m": grasp_depth_offset_m,
            },
        )
        if closing_geometry is not None:
            from embodichain.toolkits.graspkit.pg_grasp.contact_fit import (
                SampledHandGeometry,
            )

            offset = closing_geometry.body.new_tensor([0.0, 0.0, grasp_depth_offset_m])
            closing_geometry = SampledHandGeometry(
                closing_geometry.body + offset,
                closing_geometry.pads + offset,
                closing_geometry.gaps,
            )
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    algorithm = dict(
        sample_count=n_sample,
        max_candidates=max_candidates,
        approach_alignment_angle=approach_alignment_angle,
    )
    if ray_deviation_angle is not None:
        algorithm["ray_deviation_angle"] = ray_deviation_angle
    collision = ParallelJawGraspCollisionCfg(filter_ground_collision=False)
    qualify = None
    if closing_geometry is not None:
        from embodichain.compute.geometry.gripper import closing_ground_clearance

        def qualify(world: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
            return (
                closing_ground_clearance(
                    closing_geometry.body,
                    closing_geometry.pads,
                    closing_geometry.gaps,
                    widths,
                    world,
                    ground_height=closing_ground_height_m,
                )
                >= closing_ground_clearance_m
            )

    return AntipodalGraspPoseGenerator(
        **grasp_generator_parameters(model),
        collision_geometry=geometry,
        validated_labels=ValidatedGraspCache.from_geometry(
            hand,
            algorithm,
            collision,
            geometry,
            qualify=qualify,
            force_refresh=force_refresh,
        ),
        **(
            {
                "closing_geometry": closing_geometry,
                "closing_ground_height_m": closing_ground_height_m,
                "closing_ground_clearance_m": closing_ground_clearance_m,
            }
            if closing_geometry is not None
            else {}
        ),
        algorithm_cfg=AntipodalGraspPoseGeneratorCfg(**algorithm),
        collision_cfg=collision,
        annotation_cfg=GraspAnnotationCfg(
            selection_mode="whole_mesh",
            viser_port=11801,
            force_refresh=force_refresh,
        ),
    )


def create_ur5_gripper_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    tcp_z: float | None = None,
    *,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build a UR5 arm + DH_PGI_140_80 gripper robot configuration.

    The arm is taken from :class:`~embodichain.extensions.robots.universal_robots.ur_robot.URRobotCfg`
    so the URDF, joint names and drive defaults match the canonical UR family
    config. The gripper and tool-center-point offset are added on top to match
    the existing atomic-skill tutorial setups.

    .. attention::
        :class:`~embodichain.lab.sim.cfg.URDFCfg` defaults to upper-casing joint
        names during multi-component assembly. The override dict passed to
        :meth:`URRobotCfg.from_dict` sets
        ``urdf_cfg.name_case = {"joint": "lower", "link": "lower"}`` so the
        assembled robot keeps the source URDF's lowercase joint names
        (``joint1``..``joint6`` and ``gripper_finger1_joint_1``), matching the
        control parts produced by
        :class:`~embodichain.extensions.robots.universal_robots.ur_robot.URRobotCfg`.

    Args:
        init_pos: Initial root position of the robot in the arena.
        tcp_z: Explicit local-Z override; omission uses the UR5/PGI preset.
        tcp_point: Named sample tool point in the fixture preset.

    Returns:
        A fully populated :class:`~embodichain.lab.sim.cfg.RobotCfg`.
    """
    qpos = (
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0, 0.0, 0.0]
        if init_qpos is None
        else list(init_qpos)
    )
    return URRobotCfg.from_dict(
        {
            "robot_type": "ur5",
            "uid": "UR5",
            "urdf_cfg": {
                "components": [
                    {
                        "component_type": "hand",
                        "urdf_path": GRIPPER_URDF_PATH,
                    }
                ],
            },
            "control_parts": {
                "eef": [GRIPPER_HAND_JOINT_PATTERN],
            },
            "joint_drive_props": {
                "stiffness": {
                    "arm": 5e4,
                    GRIPPER_HAND_JOINT_PATTERN: 1e3,
                },
                "damping": {
                    "arm": 5e3,
                    GRIPPER_HAND_JOINT_PATTERN: 1e2,
                },
                "max_effort": {
                    "arm": 1e6,
                    GRIPPER_HAND_JOINT_PATTERN: 1e4,
                },
            },
            "solver_cfg": {
                "arm": {
                    "tcp": sample_tool_tcp("ur5", point=tcp_point, tcp_z=tcp_z),
                    "user_qpos_limits": _UR_TUTORIAL_QPOS_LIMITS,
                }
            },
            "init_qpos": qpos,
            "init_pos": init_pos,
        }
    )


_FRANKA_URDF_DIR: dict[str, str] = {
    "panda": "Panda",
}

# Default init_qpos: arm in a neutral ready pose, fingers open.
# Derived from the Isaac Lab Franka Emika Panda reference configuration.
_FRANKA_DEFAULT_INIT_QPOS = [
    0.0,  # Joint1
    -0.569,  # Joint2
    0.0,  # Joint3
    -2.810,  # Joint4
    0.0,  # Joint5
    3.037,  # Joint6
    0.741,  # Joint7
    0.04,  # finger_joint1
    0.04,  # finger_joint2 (mimic of finger_joint1)
]

_FRANKA_ARM_JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]

# DH Robotics PGI-140-80 parallel gripper mounted on the arm-only Panda flange.
_PGI_URDF_PATH = "DH_PGI_140_80/DH_PGI_140_80.urdf"
_PGI_JOINT = "gripper_finger1_joint_1"
_PGI_FINGER_LINKS = ["gripper_finger1_link_1", "gripper_finger2_link_1"]
_PGI_TCP = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.17],
    [0.0, 0.0, 0.0, 1.0],
]


def _newton_gripper_contacts(link_names_expr: list[str]) -> LinkPhysicsOverrideCfg:
    """Return the Newton fingertip contact group for the given finger links."""
    return LinkPhysicsOverrideCfg(
        link_names_expr=list(link_names_expr),
        attrs=RigidBodyPhysicsCfg(
            collision_props=NewtonCollisionPropertiesCfg(condim=4),
            material_props=NewtonRigidBodyMaterialCfg(
                ke=40000.0,
                kd=400.0,
                torsional_friction=0.1,
                rolling_friction=0.01,
            ),
        ),
    )


def _resolve_robot_type(init_dict: dict, default: str) -> str:
    """Return the requested Franka variant, rejecting unknown ones."""
    robot_type = init_dict.get("robot_type", default)
    if robot_type not in _FRANKA_URDF_DIR:
        raise ValueError(
            f"Unknown Franka robot_type: {robot_type!r}. "
            f"Expected one of {sorted(_FRANKA_URDF_DIR)}."
        )
    return robot_type


@configclass
class _FrankaPgiCfg(RobotCfg):
    """Scene-local Panda and PGI assembly, outside the official robot catalog.

    The arm-only Panda URDF is assembled with the ``DH_PGI_140_80`` parallel
    gripper on the ``fr3_link8`` flange. The configuration owns the whole
    assembly: the ``arm`` and ``eef`` control parts, the PGI finger drive and
    open initial state, the PGI tool center point, and the Newton fingertip
    contacts on the PGI finger links. End-effector settings are owned by this
    explicit assembly rather than the bare Franka arm preset.

    The arm solver and the FK/IK serial chain both end at ``fr3_link8`` on the
    arm URDF used by the assembly. The solver's ``tcp`` gives the PGI tool
    center point in that frame; :meth:`build_pk_serial_chain` returns the
    flange pose without it.

    Example:

        cfg = _FrankaPgiCfg.from_dict({"init_pos": [0.5, 0.0, 0.0]})
        robot = sim.add_robot(cfg=cfg)
    """

    robot_type: str = "panda"

    @classmethod
    def from_dict(cls, init_dict: dict[str, Any]) -> _FrankaPgiCfg:
        """Initialize ``_FrankaPgiCfg`` from a dictionary.

        Args:
            init_dict: Dictionary of configuration parameters. ``robot_type``
                selects the Franka arm variant (currently ``"panda"``). All
                other keys are merged on top of the defaults via
                :func:`merge_robot_cfg`.

        Returns:
            A ``_FrankaPgiCfg`` instance.
        """
        cfg = cls()
        cfg._build_defaults(init_dict)
        return merge_robot_cfg(cfg, init_dict)

    def _build_defaults(self, init_dict: dict | None = None) -> None:
        """Populate the arm-only Panda and PGI assembly defaults.

        Args:
            init_dict: The raw override dict passed to ``from_dict``.
                ``robot_type`` is read from here (falling back to the class
                default).
        """
        init_dict = init_dict or {}
        self.robot_type = _resolve_robot_type(init_dict, self.robot_type)
        self.uid = "FrankaPandaPgi"

        self.urdf_cfg = URDFCfg(
            components=[
                {
                    "component_type": "arm",
                    "urdf_path": self._pk_urdf_path,
                    "transform": np.eye(4),
                },
                {
                    "component_type": "hand",
                    "urdf_path": get_data_path(_PGI_URDF_PATH),
                    "transform": np.eye(4),
                },
            ]
        )

        self.control_parts = {
            "arm": list(_FRANKA_ARM_JOINTS),
            "eef": [_PGI_JOINT],
        }

        self.solver_cfg = {
            "arm": FEPSolverCfg(
                end_link_name="fr3_link8",
                root_link_name="base",
                tcp=[list(row) for row in _PGI_TCP],
                redundancy_search=True,
            ),
        }

        self.joint_drive_props = JointDrivePropertiesCfg(
            drive_type="force",
            stiffness={"fr3_joint[1-7]": 1e4, _PGI_JOINT: 1e3},
            damping={"fr3_joint[1-7]": 1e3, _PGI_JOINT: 1e2},
            max_effort={"fr3_joint[1-7]": 1e5, _PGI_JOINT: 1e4},
        )
        self.link_attrs = {
            "newton_gripper_contacts": _newton_gripper_contacts(_PGI_FINGER_LINKS)
        }

        # Arm in the stock ready pose; both PGI finger joints open.
        self.init_qpos = [*_FRANKA_DEFAULT_INIT_QPOS[:7], 0.0, 0.0]

    @property
    def _pk_urdf_path(self) -> str:
        """Arm-only URDF used by both the assembly and the FK/IK chain."""
        urdf_dir = _FRANKA_URDF_DIR[self.robot_type]
        return get_data_path(f"Franka/{urdf_dir}/{urdf_dir}.urdf")

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs: Any
    ) -> dict[str, pk.SerialChain]:
        """Build the pytorch-kinematics serial chain for the arm.

        The chain uses the arm solver's root and end links, so its end pose is
        the ``fr3_link8`` flange; compose it with the solver ``tcp`` to obtain
        the PGI tool center point.

        Args:
            device: The device to which the chain will be moved. Defaults to CPU.
            **kwargs: Additional arguments for building the serial chain.

        Returns:
            A ``{"arm": pk.SerialChain}`` mapping.
        """
        from embodichain.lab.sim.utility.solver_utils import create_pk_serial_chain

        solver = self.solver_cfg["arm"]
        chain = create_pk_serial_chain(
            urdf_path=self._pk_urdf_path,
            device=device,
            end_link_name=solver.end_link_name,
            root_link_name=solver.root_link_name,
        )
        return {"arm": chain}


def _create_franka_native_hand_cfg(overrides: dict[str, Any] | None = None) -> RobotCfg:
    """Resolve the official explicit FR3/hand assembly without creating a Gym."""
    from embodichain.extensions.tasks.configs import get_config_path
    from embodichain.robot_registry import resolve_robot_cfg

    from embodichain.lab.gym.utils.composition import resolve_gym_components

    path = get_config_path("components/embodiments/franka_panda.yaml")
    physical = resolve_gym_components(
        {"embodiment": {"component": str(path)}}, base_dir=Path(path).parent
    )
    values = dict(physical.config["robot"])
    cfg = resolve_robot_cfg(values.pop("class_type"), values)
    return merge_robot_cfg(cfg, overrides or {})


def _create_franka_pgi_cfg(overrides: dict[str, Any]) -> RobotCfg:
    """Build the benchmark-owned Panda/PGI assembly with caller overrides."""
    return _FrankaPgiCfg.from_dict(overrides)


def _create_franka_robotiq_cfg(overrides: dict[str, Any]) -> RobotCfg:
    """Mount Robotiq on the bare Franka with flange-local FK and tool TCP."""
    cfg = FrankaPandaCfg.from_dict({})
    cfg.urdf_cfg.add_component(
        "hand", get_data_path(ROBOTIQ_2F_140_URDF_PATH), np.eye(4)
    )
    cfg.control_parts["eef"] = list(_ROBOTIQ_HAND_JOINTS)
    cfg.init_qpos = list(cfg.init_qpos[:7]) + [0.0] * 6
    cfg.solver_cfg["arm"].tcp = sample_tool_tcp("franka", gripper="robotiq_2f_140")
    # Native stiffness and damping with the reduced closing torque.
    hand_drives = resolve_gripper_defaults("RobotiqArg2F140")["joint_drive_props"]
    for field in ("stiffness", "damping"):
        for joint in _ROBOTIQ_HAND_JOINTS:
            getattr(cfg.joint_drive_props, field)[joint] = hand_drives[field]
    for joint in _ROBOTIQ_HAND_JOINTS:
        cfg.joint_drive_props.max_effort[joint] = _ROBOTIQ_MAX_EFFORT
    # The native compliant mimic lets the linkage fold under a held load, so the
    # pads lose parallel contact and the object slips. Couple it rigidly.
    cfg.mimic_compliance = {"finger_joint": MimicComplianceCfg(0.0, 0.0)}
    # Position-only replay lags a 1e4 servo by tens of mrad at the end of a
    # move; this stiffness matches the Panda arm preset.
    cfg.joint_drive_props.stiffness["fr3_joint[1-7]"] = 1e5
    # Omitted drive fields keep the URDF values since #1168, which gave the
    # arm 0.2 joint friction, scaled by constraint force in PhysX. The
    # calibration ran with the former zero, and pushes lost rows without it.
    cfg.joint_drive_props.friction = {"fr3_joint[1-7]": 0.0}
    cfg.link_attrs = {
        **(cfg.link_attrs or {}),
        "newton_gripper_contacts": _newton_gripper_contacts(
            ["left_inner_finger_pad", "right_inner_finger_pad"]
        ),
    }
    return merge_robot_cfg(cfg, overrides)


def create_franka_panda_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    *,
    tcp_z: float | None = None,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build the Franka arm + PGI gripper configuration for the tutorials.

    The local assembly configuration owns the assembly,
    control parts, drives, gripper contacts, and flange kinematic chain. The
    sample owns its placement, initial pose, and TCP calibration in
    ``tcp_presets.py``. The shared scenes place manipulation targets on the
    robot's negative-X side, so the base is rotated 180 degrees.

    Args:
        init_pos: Initial root position of the robot in the arena.
        init_qpos: Optional full robot joint configuration.
        tcp_z: Explicit local-Z override; omission uses the Franka/PGI preset.
        tcp_point: Named sample tool point in the fixture preset.

    Returns:
        A fully populated :class:`~embodichain.lab.sim.cfg.RobotCfg`.
    """
    overrides = {
        "uid": "FrankaPanda",
        "init_pos": init_pos,
        "init_rot": _FRANKA_TUTORIAL_BASE_ROTATION,
        "solver_cfg": {
            "arm": {
                "tcp": sample_tool_tcp("franka", point=tcp_point, tcp_z=tcp_z),
            }
        },
    }
    if init_qpos is not None:
        overrides["init_qpos"] = list(init_qpos)
    return _create_franka_pgi_cfg(overrides)


def create_ur10_robotiq_robot_cfg(
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    *,
    tcp_point: ToolPoint = "default",
    **kwargs: object,
) -> RobotCfg:
    """Build a UR10 arm with a six-DOF Robotiq 2F-140 gripper.

    The hand control part is intentionally expressed as one regular expression.
    Robot materialization expands it over the six active finger/knuckle joints
    while excluding the gripper's fixed joints. The solver TCP includes the
    Robotiq mounting rotation and its 0.21 m tool offset. Legacy PGI ``tcp_z``
    arguments do not replace this fixture's full mounting transform.

    Args:
        init_pos: Initial root position of the robot in the arena.
        init_qpos: Optional full 12-DOF arm-plus-hand configuration.
        tcp_point: Named sample tool point; Robotiq uses one calibrated pose.

    Returns:
        A UR10/Robotiq configuration exposing ``arm`` and six-joint ``eef``
        control parts.
    """
    qpos = (
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0] + [0.0] * 6
        if init_qpos is None
        else list(init_qpos)
    )
    if len(qpos) != 12:
        raise ValueError(
            "UR10/Robotiq init_qpos must contain 12 values: six arm and six "
            f"gripper joints, got {len(qpos)}."
        )
    return URRobotCfg.from_dict(
        {
            "robot_type": "ur10",
            "uid": "UR10Robotiq2F140",
            "urdf_cfg": {
                "components": [
                    {
                        "component_type": "hand",
                        "urdf_path": get_data_path(ROBOTIQ_2F_140_URDF_PATH),
                    }
                ],
            },
            "control_parts": {
                "eef": [ROBOTIQ_HAND_JOINT_PATTERN],
            },
            "joint_drive_props": {
                "stiffness": {ROBOTIQ_HAND_JOINT_PATTERN: 1e3},
                "damping": {ROBOTIQ_HAND_JOINT_PATTERN: 1e2},
                "max_effort": {ROBOTIQ_HAND_JOINT_PATTERN: 1e3},
            },
            "solver_cfg": {
                "arm": {
                    "tcp": sample_tool_tcp("ur10", point=tcp_point),
                    "user_qpos_limits": _UR_TUTORIAL_QPOS_LIMITS,
                }
            },
            "init_qpos": qpos,
            "init_pos": init_pos,
        }
    )


def create_tutorial_robot_cfg(
    robot_type: TutorialRobot,
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    **kwargs: object,
) -> RobotCfg:
    """Build a selected tutorial arm with the common PGI gripper contract.

    Args:
        robot_type: Tutorial robot family to construct.
        init_pos: Initial root position of the robot in its arena.
        init_qpos: Optional full robot joint configuration.

    Returns:
        A UR5, Franka, or UR10/Robotiq robot configuration exposing ``arm``
        and ``eef``.

    Raises:
        ValueError: If ``robot_type`` is not supported.
    """
    if robot_type == "ur5":
        return create_ur5_gripper_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    if robot_type == "franka":
        return create_franka_panda_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    if robot_type == "ur10":
        return create_ur10_robotiq_robot_cfg(
            init_pos=init_pos,
            init_qpos=init_qpos,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported tutorial robot {robot_type!r}; expected one of {TUTORIAL_ROBOTS}."
    )


DUAL_UR5_INIT_POS = (1.95, 0.0, 0.1)


DUAL_UR5_INIT_ROT = (0.0, 0.0, -90.0)


def make_yaw_transform(xyz: tuple[float, float, float], yaw: float) -> np.ndarray:
    """Build a homogeneous transform from translation and world yaw."""
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.array(
        (
            (cos_yaw, -sin_yaw, 0.0),
            (sin_yaw, cos_yaw, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )
    transform[:3, 3] = np.asarray(xyz, dtype=np.float32)
    return transform


def create_dual_tutorial_robot_cfg(
    *,
    robot_type: TutorialRobot,
    uid: str,
    urdf_name: str,
    tcp_z: float | None = None,
    gripper: Literal["robotiq_2f_140", "panda_hand"] | None = None,
    solver: Literal["ur", "pytorch"] = "ur",
    ur_ik_nearest_weight: Sequence[float] | None = None,
    pytorch_num_samples: int = 30,
    init_pos: Sequence[float] = DUAL_UR5_INIT_POS,
    init_rot: Sequence[float] = DUAL_UR5_INIT_ROT,
    left_arm_home: Sequence[float] | None = None,
    right_arm_home: Sequence[float] | None = None,
    hand_stiffness: float = 1e3,
    hand_damping: float = 1e2,
    hand_max_effort: float | None = None,
) -> RobotCfg:
    """Build a dual tutorial robot from the selected arm and hand.

    Franka retains its preset FEP analytical solver and redundancy search.
    ``solver="ur"`` selects the analytical solver for UR5 and UR10, while
    ``solver="pytorch"`` explicitly selects numerical IK for any preset.
    UR5 and Franka default to the PGI hand; Handover explicitly selects the
    six-joint Robotiq 2F-140, which UR10 already uses. ``panda_hand`` composes
    two bare arms and two authored hand components, preserving their two finger
    joints and native hand TCP instead of attaching a separate PGI hand.
    The Robotiq TCP includes the
    mounting rotation and an independently calibrated tool offset. Control-part
    names and downstream action bindings stay identical across robot choices.

    Args:
        robot_type: Arm family to mount on both sides.
        uid: Simulation robot identifier.
        urdf_name: Cache name for the assembled dual-arm URDF.
        tcp_z: Optional local-Z override for PGI or an explicitly selected
            Robotiq hand, applied to both arms while retaining mounting rotation.
            Omission selects the fixture's calibrated handover TCP. Legacy
            implicit UR10/Robotiq callers retain their separate calibration.
        gripper: Explicit mounted hand selection. Native ``panda_hand`` is
            Franka-only and rejects ``tcp_z`` because its URDF owns the TCP.
            Robotiq retains its mounting rotation when overriding ``tcp_z``.
        solver: UR solver selection; Franka retains its preset unless
            ``"pytorch"`` is explicitly selected.
        ur_ik_nearest_weight: Optional nearest-solution weights for UR IK.
        pytorch_num_samples: Seed count when explicitly selecting PyTorch IK.
        init_pos: Root position of the assembled robot.
        init_rot: Root xyz Euler rotation in degrees.
        left_arm_home: Optional left-arm initial configuration.
        right_arm_home: Optional right-arm initial configuration.
        hand_stiffness: Hand joint drive stiffness.
        hand_damping: Hand joint drive damping.
        hand_max_effort: Hand joint maximum effort. ``None`` selects the
            Franka Robotiq closing torque, or 1e4 for other hands.

    Returns:
        A dual-arm robot configuration with two matching grippers.
    """
    if gripper not in (None, "robotiq_2f_140", "panda_hand"):
        raise ValueError(f"Unknown dual sample gripper {gripper!r}")
    native_panda = gripper == "panda_hand"
    if native_panda:
        if robot_type != "franka":
            raise ValueError("panda_hand requires robot_type='franka'.")
        if tcp_z is not None:
            raise ValueError("panda_hand uses its native URDF TCP; omit tcp_z.")
        base_cfg = _create_franka_native_hand_cfg(
            {"init_rot": list(_FRANKA_TUTORIAL_BASE_ROTATION)}
        )
    elif gripper == "robotiq_2f_140" and robot_type == "franka":
        base_cfg = _create_franka_robotiq_cfg(
            {"init_rot": list(_FRANKA_TUTORIAL_BASE_ROTATION)}
        )
    else:
        base_cfg = create_tutorial_robot_cfg(robot_type)
    if gripper == "robotiq_2f_140":
        old_hand_patterns = tuple(base_cfg.control_parts["eef"])
        hand_component = base_cfg.urdf_cfg.components["hand"]
        base_cfg.urdf_cfg.add_component(
            "hand",
            get_data_path(ROBOTIQ_2F_140_URDF_PATH),
            hand_component["transform"],
            **hand_component.get("params", {}),
        )
        # Commands follow the authored linkage order, independently of native
        # joint traversal order and the signs of its mimic followers.
        base_cfg.control_parts["eef"] = list(_ROBOTIQ_HAND_JOINTS)
        base_cfg.init_qpos = (
            base_cfg.init_qpos[: len(base_cfg.control_parts["arm"])] + [0.0] * 6
        )
        # Drop retired PGI drive selectors before adding Robotiq's six joints.
        for field in base_cfg.joint_drive_props.__dataclass_fields__:
            rules = getattr(base_cfg.joint_drive_props, field)
            if isinstance(rules, dict):
                for pattern in old_hand_patterns:
                    rules.pop(pattern, None)
    base_solver = base_cfg.solver_cfg["arm"]
    tcp = (
        base_solver.tcp
        if native_panda
        else sample_tool_tcp(
            robot_type,
            point="handover",
            tcp_z=(
                tcp_z
                if gripper == "robotiq_2f_140"
                or (robot_type != "ur10" and gripper is None)
                else None
            ),
            gripper=gripper,
        )
    )
    if solver == "ur":
        base_solver.tcp = tcp
        if robot_type in {"ur5", "ur10"}:
            base_solver.ik_nearest_weight = ur_ik_nearest_weight
    else:
        base_solver = PytorchSolverCfg(
            end_link_name=base_solver.end_link_name,
            root_link_name=base_solver.root_link_name,
            tcp=tcp,
            num_samples=pytorch_num_samples,
            user_qpos_limits=base_solver.user_qpos_limits,
        )
        base_cfg.solver_cfg["arm"] = base_solver

    hand_joint_patterns = (
        ["fr3_finger_joint[1-2]"] if native_panda else base_cfg.control_parts["eef"]
    )
    if hand_max_effort is None:
        hand_max_effort = (
            _ROBOTIQ_MAX_EFFORT
            if gripper == "robotiq_2f_140" and robot_type == "franka"
            else 1e4
        )
    for property_name, value in (
        ("stiffness", hand_stiffness),
        ("damping", hand_damping),
        ("max_effort", hand_max_effort),
    ):
        for hand_joint_pattern in hand_joint_patterns:
            getattr(base_cfg.joint_drive_props, property_name)[
                hand_joint_pattern
            ] = value

    arm_facing_rotation = make_yaw_transform(
        (0.0, 0.0, 0.0),
        math.radians(float(base_cfg.init_rot[2])),
    )
    mounts = {
        "left": make_yaw_transform((-0.3, -1.45, 0.4), np.pi / 2) @ arm_facing_rotation,
        "right": make_yaw_transform((0.3, -1.45, 0.4), np.pi / 2) @ arm_facing_rotation,
    }
    cfg = build_dual_arm_cfg(base_cfg, mounts)

    # ``build_dual_arm_cfg`` duplicates the arm component and all control
    # parts. Tutorial robots intentionally keep their gripper as a separate
    # URDF component, so mount one copy on each assembled arm as well.
    cfg.urdf_cfg.fname = urdf_name
    hand_component = base_cfg.urdf_cfg.components["hand"]
    for side in ("left", "right"):
        cfg.urdf_cfg.add_component(
            f"{side}_hand",
            hand_component["urdf_path"],
            hand_component["transform"],
            **hand_component.get("params", {}),
        )
    if native_panda:
        cfg.link_attrs = {
            "newton_gripper_contacts": _newton_gripper_contacts(
                [
                    f"{side}_fr3_{finger}finger"
                    for side in ("left", "right")
                    for finger in ("left", "right")
                ]
            )
        }
    elif gripper == "robotiq_2f_140":
        cfg.link_attrs = {
            "newton_gripper_contacts": _newton_gripper_contacts(
                [
                    "left_inner_finger_pad",
                    "left_right_inner_finger_pad",
                    "right_left_inner_finger_pad",
                    "right_inner_finger_pad",
                ]
            )
        }

    arm_dof = len(base_cfg.control_parts["arm"])
    base_arm_home = list(base_cfg.init_qpos[:arm_dof])
    base_hand_home = list(base_cfg.init_qpos[arm_dof:])
    if left_arm_home is None:
        left_arm_home = base_arm_home
    if right_arm_home is None:
        right_arm_home = base_arm_home
    if len(left_arm_home) != arm_dof or len(right_arm_home) != arm_dof:
        raise ValueError(
            f"Dual {robot_type} arm homes must each contain {arm_dof} joints."
        )

    cfg.uid = uid
    cfg.init_pos = list(init_pos)
    cfg.init_rot = list(init_rot)
    # DexSim traverses the two arm branches breadth-first, so their active
    # joints appear left/right interleaved even though the URDF components are
    # emitted one after the other. Match that runtime order before appending
    # the two gripper components.
    cfg.init_qpos = (
        [
            qpos
            for joint_pair in zip(left_arm_home, right_arm_home, strict=True)
            for qpos in joint_pair
        ]
        + base_hand_home
        + base_hand_home
    )
    return cfg


def get_local_vertices(obj: RigidObject) -> torch.Tensor:
    """Return scaled local vertices from the first environment."""
    return obj.get_vertices(env_ids=[0], scale=True)[0]


def compute_local_bounds(
    vertices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a local mesh axis-aligned bounding box."""
    return vertices.min(dim=0).values, vertices.max(dim=0).values


def transform_points(pose: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Transform local points by a homogeneous pose."""
    return points @ pose[:3, :3].transpose(0, 1) + pose[:3, 3]


def compute_world_bounds(
    object_pose: torch.Tensor,
    local_vertices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a world-space AABB for local mesh vertices."""
    world_vertices = transform_points(object_pose, local_vertices)
    return world_vertices.min(dim=0).values, world_vertices.max(dim=0).values


def normalize_vector(vector: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """Normalize a vector with a deterministic degenerate fallback."""
    norm = torch.linalg.norm(vector)
    if norm < 1e-6:
        return fallback.to(device=vector.device, dtype=vector.dtype)
    return vector / norm


def rotate_pose_about_world_z(pose: torch.Tensor, yaw_deg: float) -> torch.Tensor:
    """Rotate pose orientation about world Z while preserving translation."""
    yaw = math.radians(yaw_deg)
    rot = torch.eye(3, dtype=pose.dtype, device=pose.device)
    rot[0, 0] = math.cos(yaw)
    rot[0, 1] = -math.sin(yaw)
    rot[1, 0] = math.sin(yaw)
    rot[1, 1] = math.cos(yaw)
    rotated_pose = pose.clone()
    rotated_pose[:3, :3] = rot @ pose[:3, :3]
    return rotated_pose
