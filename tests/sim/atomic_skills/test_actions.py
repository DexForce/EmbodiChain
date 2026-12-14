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

"""Tests for built-in atomic skills under the plan/invocation contract."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Literal, TypeVar
from unittest.mock import Mock

import pytest
import torch

from embodichain.compute.geometry.rigid import nearest_half_turn_pose
from embodichain.lab.sim.affordance.interactions import _orthogonal_xy_from_z
from embodichain.lab.sim.atomic_skills import (
    SkillBinding,
    SkillInvocation,
    SkillPlan,
    AffordanceSample,
    AffordanceSamplingContext,
    Affordance,
    AntipodalAffordance,
    AssembleAffordance,
    AssembleGoal,
    AtomicSkill,
    AtomicSkillEngine,
    AxisAlign,
    AxisAlignAffordance,
    AxisAlignGoal,
    AxisAlignOptions,
    ControlPartCommandProfile,
    CoordinatedPickGoal,
    CoordinatedPickment,
    CoordinatedPickmentOptions,
    CoordinatedPlacement,
    CoordinatedPlacementGoal,
    CoordinatedPlacementOptions,
    EndEffectorPoseGoal,
    EntityState,
    ExecutionEventKind,
    GraspGoal,
    HandOver,
    HandOverGoal,
    HandOverOptions,
    HeldObjectPoseGoal,
    HeldObjectState,
    JointPositionGoal,
    JointPositionPayload,
    JointPositionTarget,
    MotionPolicy,
    MoveEndEffector,
    MoveEndEffectorOptions,
    MoveHeldObject,
    MoveHeldObjectOptions,
    MoveJoints,
    MoveJointsOptions,
    ObjectSemantics,
    ObservedArticulationJointState,
    ObservedJointTrajectory,
    OpenDoor,
    OpenDoorAffordance,
    OpenDoorGoal,
    OpenDoorOptions,
    PARK_COMMAND,
    PickUp,
    PickUpOptions,
    Place,
    PlaceGoal,
    PlaceOptions,
    Pour,
    PourGoal,
    PourOptions,
    PourTarget,
    PlanningContext,
    Press,
    PressAffordance,
    PressGoal,
    PressOptions,
    PushObject,
    PushObjectGoal,
    PushObjectOptions,
    PushObjectToolCalibration,
    SlideAffordance,
    Slide,
    SlideGoal,
    SlideJointTarget,
    SlideOptions,
    RobotObservation,
    SceneEntityPose,
    SceneSnapshot,
    TaskState,
    TimedTrajectory,
    TwistAffordance,
    Twist,
    TwistGoal,
    TwistOptions,
)
from embodichain.lab.sim.atomic_skills.goals import collect_scene_dependencies
from embodichain.lab.sim.motion.planners import (
    TrapezoidalPlanOptions,
    TrapezoidalPlanner,
)
from embodichain.toolkits.graspkit import ParallelJawGraspPoseGenerator
from embodichain.lab.sim.motion.motion_generator import MotionGenerator
from embodichain.lab.sim.motion.planners.base_planner import CollisionWorldInfo
from embodichain.lab.sim.motion.planners import (
    MoveType,
    PlanOptions,
    PlanResult,
    PlanState,
)
from embodichain.utils.math import axis_angle_to_rotation_matrix, pose_inv

NUM_ENVS = 2
_REAL_CARTESIAN_RETIMING = MotionGenerator._interpolate_cartesian_with_limits
ARM_DOF = 6
HAND_DOF = 2
ROBOT_DOF = ARM_DOF + HAND_DOF
CONTROL_DT = 1.0 / 60.0
TEST_JOINT_VELOCITY_LIMIT = 100.0
DUAL_ARM_DOF = 2 * ARM_DOF
DUAL_ROBOT_DOF = DUAL_ARM_DOF + 2 * HAND_DOF
DOOR_ENTITY_ID = "door"
AUTOMATIC_TWIST_TARGET_CENTER = torch.tensor([1.0, 0.0, 0.0])
AUTOMATIC_TWIST_AXIS_ORIGIN = torch.tensor([0.25, -0.5, 0.75])
AUTOMATIC_TWIST_JOINT_AXIS = torch.tensor([2.0, 2.0, 1.0])
AUTOMATIC_TWIST_JOINT_AXIS_UNIT = AUTOMATIC_TWIST_JOINT_AXIS / torch.linalg.vector_norm(
    AUTOMATIC_TWIST_JOINT_AXIS
)
AUTOMATIC_TWIST_TARGET_OFFSETS = torch.tensor(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
)

ActionT = TypeVar("ActionT", bound=AtomicSkill)
_ACTION_ENGINES: dict[int, AtomicSkillEngine] = {}
_GRASP_GENERATORS: dict[int, _StubGraspPoseGenerator] = {}


def _automatic_twist_geometry() -> dict[str, torch.Tensor]:
    """Build geometry whose target centroid and revolute origin are distinct."""
    target_points = AUTOMATIC_TWIST_TARGET_CENTER + AUTOMATIC_TWIST_TARGET_OFFSETS
    articulation_neighbor = (
        AUTOMATIC_TWIST_TARGET_CENTER + 1.5 * AUTOMATIC_TWIST_JOINT_AXIS_UNIT
    )
    return {
        "target_link_point_cloud": target_points,
        "articulation_point_cloud": torch.cat(
            (target_points, articulation_neighbor.unsqueeze(0)),
            dim=0,
        ),
        "non_target_articulation_point_cloud": articulation_neighbor.unsqueeze(0),
        "target_link_revolute_joint_axis": AUTOMATIC_TWIST_JOINT_AXIS.clone(),
        "target_link_revolute_axis_origin": AUTOMATIC_TWIST_AXIS_ORIGIN.clone(),
    }


def _requested_grasp_rotations(approach_direction: torch.Tensor) -> torch.Tensor:
    z = torch.nn.functional.normalize(approach_direction.reshape(-1, 3), dim=-1)
    x, y = _orthogonal_xy_from_z(z)
    return torch.stack((-x, -y, z), dim=-1)


class _StubGraspPoseGenerator(ParallelJawGraspPoseGenerator):
    """Deterministic planning-service double used by atomic-skill tests."""

    def __init__(self) -> None:
        super().__init__(
            **{
                key: (
                    {
                        "model_id": "test_parallel_jaw",
                        "min_opening_width": 0.001,
                        "max_opening_width": 0.1,
                    }
                )[key]
                for key in ("model_id", "min_opening_width", "max_opening_width")
            }
        )

    def get_valid_grasp_poses(
        self,
        *,
        mesh_vertices: torch.Tensor,
        mesh_triangles: torch.Tensor,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
        obj_longest_axis: torch.Tensor | None = None,
        is_positive_part: bool | torch.Tensor = True,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        poses = torch.eye(4, device=obj_poses.device).repeat(len(obj_poses), 1, 1)
        poses[:, :3, :3] = _requested_grasp_rotations(approach_direction)
        if obj_longest_axis is not None:
            sign = (
                torch.as_tensor(is_positive_part, device=poses.device).to(poses) * 2 - 1
            )
            poses[:, :3, 3] = (
                obj_poses[:, :3, 3] + 0.04 * sign[..., None] * obj_longest_axis
            )
        return [
            (pose.unsqueeze(0), torch.zeros(1, device=obj_poses.device))
            for pose in poses
        ]

    def get_best_grasp_poses(
        self,
        *,
        mesh_vertices: torch.Tensor,
        mesh_triangles: torch.Tensor,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del mesh_vertices, mesh_triangles, approach_direction
        return (
            torch.ones(obj_poses.shape[0], dtype=torch.bool, device=obj_poses.device),
            torch.eye(4, dtype=torch.float32, device=obj_poses.device).repeat(
                obj_poses.shape[0], 1, 1
            ),
            torch.zeros(obj_poses.shape[0], device=obj_poses.device),
        )

    def get_dual_arm_valid_grasp_poses(
        self,
        *,
        mesh_vertices: torch.Tensor,
        mesh_triangles: torch.Tensor,
        obj_poses: torch.Tensor,
        left_to_right_arm_direction: torch.Tensor,
        approach_direction: torch.Tensor,
        middle_empty_ratio: float = 0.4,
    ) -> list[dict[str, dict[str, object]] | None]:
        del (
            mesh_vertices,
            mesh_triangles,
            left_to_right_arm_direction,
            approach_direction,
            middle_empty_ratio,
        )
        arm = {
            "is_success": True,
            "grasp_poses": torch.eye(4, dtype=torch.float32).unsqueeze(0),
            "open_lengths": torch.tensor([0.0], dtype=torch.float32),
            "total_cost": torch.tensor([0.0], dtype=torch.float32),
        }
        return [{"left": arm, "right": arm} for _ in range(obj_poses.shape[0])]


@pytest.fixture(autouse=True)
def _torch_interpolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a small torch interpolation stand-in without initializing Warp."""

    def interpolate(
        trajectory: torch.Tensor,
        interp_num: int,
        device: torch.device,
    ) -> torch.Tensor:
        indices = torch.linspace(
            0,
            trajectory.shape[1] - 1,
            interp_num,
            device=device,
        )
        lower = indices.floor().to(torch.long)
        upper = indices.ceil().to(torch.long)
        weights = (indices - lower).view(1, -1, 1)
        return torch.lerp(trajectory[:, lower], trajectory[:, upper], weights)

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.trajectory_ops.interpolate_with_distance",
        interpolate,
    )
    monkeypatch.setattr(
        "embodichain.lab.sim.motion.motion_generator.interpolate_with_distance",
        interpolate,
    )
    monkeypatch.setattr(
        "embodichain.lab.sim.motion.motion_generator.interpolate_minimum_jerk",
        lambda trajectory, minimum_sample_count, step_dt, velocity_limit, acceleration_limit: interpolate(
            trajectory, minimum_sample_count, trajectory.device
        ),
    )
    monkeypatch.setattr(
        MotionGenerator,
        "_interpolate_cartesian_with_limits",
        lambda self, target_poses, solved_keyframes, options: (
            torch.ones(
                solved_keyframes.shape[0],
                dtype=torch.bool,
                device=solved_keyframes.device,
            ),
            solved_keyframes,
        ),
    )
    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives._helpers.resample_with_distance",
        interpolate,
    )


def _robot() -> Mock:
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = ROBOT_DOF
    robot.joint_names = [f"joint_{index}" for index in range(ROBOT_DOF)]
    robot.num_instances = NUM_ENVS
    robot.control_parts = {
        "arm": object(),
        "hand": object(),
        "alternate_arm": object(),
        "alternate_hand": object(),
    }

    def get_qpos(name: str | None = None) -> torch.Tensor:
        if name in {"arm", "alternate_arm"}:
            return torch.zeros(NUM_ENVS, ARM_DOF)
        if name in {"hand", "alternate_hand"}:
            return torch.zeros(NUM_ENVS, HAND_DOF)
        return torch.zeros(NUM_ENVS, ROBOT_DOF)

    def get_joint_ids(name: str | None = None) -> list[int]:
        if name in {"arm", "alternate_arm"}:
            return list(range(ARM_DOF))
        if name in {"hand", "alternate_hand"}:
            return list(range(ARM_DOF, ROBOT_DOF))
        return list(range(ROBOT_DOF))

    def get_qvel_limits(
        name: str | None = None,
        joint_ids: list[int] | None = None,
    ) -> torch.Tensor:
        ids = get_joint_ids(name) if joint_ids is None else joint_ids
        return torch.ones(NUM_ENVS, len(ids))

    def compute_ik(
        pose: torch.Tensor | None = None,
        name: str | None = None,
        joint_seed: torch.Tensor | None = None,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert joint_seed is not None
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed.clone()

    def compute_fk(
        qpos: torch.Tensor | None = None,
        name: str | None = None,
        to_matrix: bool = True,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        count = NUM_ENVS if qpos is None else qpos.shape[0]
        if env_ids is not None:
            assert count == len(env_ids)
        return torch.eye(4).repeat(count, 1, 1)

    def compute_batch_fk(
        qpos: torch.Tensor,
        name: str | None = None,
        to_matrix: bool = True,
    ) -> torch.Tensor:
        return (
            torch.eye(4).reshape(1, 1, 4, 4).repeat(qpos.shape[0], qpos.shape[1], 1, 1)
        )

    robot.get_qpos.side_effect = get_qpos
    robot.get_joint_ids.side_effect = get_joint_ids
    robot.get_qvel_limits.side_effect = get_qvel_limits
    robot.compute_ik.side_effect = compute_ik

    def compute_batch_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep the existing geometry/failure hooks in this action test double;
        # MotionGenerator itself must call the waypoint-batched robot API.
        results = [
            robot.compute_ik(
                pose=pose[:, index],
                name=name,
                joint_seed=joint_seed[:, index],
            )
            for index in range(pose.shape[1])
        ]
        return (
            torch.stack([valid for valid, _ in results], dim=1),
            torch.stack([qpos for _, qpos in results], dim=1),
        )

    robot.get_solver.return_value = SimpleNamespace(supports_continuous_batch_ik=False)
    robot.compute_batch_ik.side_effect = compute_batch_ik
    robot.compute_fk.side_effect = compute_fk
    robot.compute_batch_fk.side_effect = compute_batch_fk
    robot.get_qvel_limits.return_value = torch.full((NUM_ENVS, ROBOT_DOF), torch.inf)
    robot.mimic_ids = []
    robot.mimic_parents = []
    robot.mimic_multipliers = []
    return robot


def _motion_generator() -> MotionGenerator:
    generator = object.__new__(MotionGenerator)
    generator.robot = _robot()
    generator.device = torch.device("cpu")
    generator.planner = Mock()
    generator.planner.cfg.planner_type = "stub"
    generator.planner.collision_world_info = None
    generator.planner.preserve_plan_samples = False
    generator.planner.supports_move_type.return_value = False
    generator.planner.default_plan_options.return_value = PlanOptions()
    generator.planner.with_motion_context.side_effect = (
        lambda options, *, start_qpos, control_part: options
    )
    generator._solve_cartesian_waypoints = Mock(
        wraps=generator._solve_cartesian_waypoints
    )
    return generator


def _cartesian_targets(generator: MotionGenerator) -> list[torch.Tensor]:
    """Inspect path order independently of batched solver dispatch order."""
    return [
        pose
        for call in generator._solve_cartesian_waypoints.call_args_list
        for pose in call.args[0].unbind(dim=1)
    ]


def _bind_action(
    generator: MotionGenerator,
    action: ActionT,
    control_profiles: dict[str, ControlPartCommandProfile] | None = None,
    *,
    env_ids: tuple[int, ...] | None = None,
) -> ActionT:
    """Bind one configured action to an engine-owned test backend."""
    if isinstance(action, CoordinatedPickment):
        generator.robot.get_qvel_limits.side_effect = (
            lambda name=None, joint_ids=None: torch.full(
                (
                    NUM_ENVS,
                    len(
                        generator.robot.get_joint_ids(name)
                        if joint_ids is None
                        else joint_ids
                    ),
                ),
                TEST_JOINT_VELOCITY_LIMIT,
            )
        )
    profiles = {
        name: ControlPartCommandProfile.joint_positions(
            open=torch.zeros(len(generator.robot.get_joint_ids(name=name))),
            grasp=torch.ones(len(generator.robot.get_joint_ids(name=name))),
        )
        for name in generator.robot.control_parts
        if "hand" in name
    }
    profiles.update({} if control_profiles is None else control_profiles)
    grasp_generator = _StubGraspPoseGenerator()
    engine = AtomicSkillEngine(
        generator,
        env_ids=env_ids,
        control_profiles=profiles,
        grasp_pose_generators={
            name: grasp_generator
            for name in generator.robot.control_parts
            if "hand" in name
        },
        load_builtins=False,
    )
    engine.register(action)
    _ACTION_ENGINES[id(action)] = engine
    _GRASP_GENERATORS[id(action)] = grasp_generator
    return action


def _plan_action(
    action: AtomicSkill,
    invocation: SkillInvocation,
    context: PlanningContext,
):
    """Resolve a caller-owned invocation before calling the action planner."""
    return action.plan(action.resolve_request(invocation), context)


def _context(
    task: TaskState | None = None,
    *,
    scene: SceneSnapshot | None = None,
    timestamp: float = 0.0,
) -> PlanningContext:
    qpos = torch.zeros(NUM_ENVS, ROBOT_DOF)
    return PlanningContext(
        robot=RobotObservation(
            timestamp=timestamp,
            qpos=qpos,
            qvel=torch.zeros_like(qpos),
        ),
        task=task or TaskState.empty(batch_size=NUM_ENVS, device="cpu"),
        scene=SceneSnapshot.empty() if scene is None else scene,
        env_ids=torch.arange(NUM_ENVS),
        control_dt=CONTROL_DT,
    )


def _target_scene(
    pose: torch.Tensor,
    *,
    timestamp: float,
    version: int,
) -> SceneSnapshot:
    """Build a versioned target snapshot for late-bound grasp tests."""
    return SceneSnapshot(
        timestamp=timestamp,
        version=version,
        entities={"target": EntityState(pose)},
    )


def _door_scene(
    pose: torch.Tensor | None = None,
    *,
    hinge_position: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> SceneSnapshot:
    """Build a handle pose and live parent-hinge observation."""
    if pose is None:
        pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    if hinge_position is None:
        hinge_position = torch.zeros(NUM_ENVS, 1)
    return SceneSnapshot(
        timestamp=0.0,
        version=0,
        entities={"target": EntityState(pose)},
        articulation_joints={
            (DOOR_ENTITY_ID, "door_hinge"): ObservedArticulationJointState(
                hinge_position,
                valid_mask,
            )
        },
    )


def _binding(
    action: AtomicSkill,
    *,
    motion: str = "arm",
    grasp: str = "hand",
) -> SkillBinding:
    """Bind one single-participant action through its owning engine."""
    contract = type(action).__dict__.get("binding_contract")
    assert contract is not None
    endpoint_parts = {
        "motion": motion,
        "grasp": grasp,
        "interaction": grasp,
    }
    return _ACTION_ENGINES[id(action)].bind_control_parts(
        action.skill_id,
        {
            slot.slot_id: {
                endpoint.endpoint_id: endpoint_parts[endpoint.endpoint_id]
                for endpoint in slot.endpoints
            }
            for slot in contract.slots
        },
    )


def _invocation(
    action: AtomicSkill,
    goal,
    *,
    sample_count: int = 20,
) -> SkillInvocation:
    return SkillInvocation(
        skill_id=action.skill_id,
        goal=goal,
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=sample_count),
    )


def _joint_trajectory(plan: SkillPlan) -> TimedTrajectory:
    """Return the owned planner trajectory for a joint-feedback plan."""
    assert plan.joint_trajectory is not None
    return plan.joint_trajectory


def _joint_command_positions(
    plan: SkillPlan,
    control_part: str,
) -> torch.Tensor:
    """Stack runtime joint commands sent to one concrete control part."""
    return torch.stack(
        [payload.positions for payload in _joint_command_payloads(plan, control_part)],
        dim=1,
    )


def _joint_command_payloads(
    plan: SkillPlan,
    control_part: str,
) -> tuple[JointPositionPayload, ...]:
    """Return runtime joint payloads sent to one concrete control part."""
    payloads: list[JointPositionPayload] = []
    for frame in plan.commands.frames:
        matching = [
            command
            for command in frame.commands
            if isinstance(command.target, JointPositionTarget)
            and command.target.control_part == control_part
        ]
        assert len(matching) == 1
        payload = matching[0].payload
        assert isinstance(payload, JointPositionPayload)
        payloads.append(payload)
    return tuple(payloads)


def _semantics(*, entity_id: str = "test_object") -> ObjectSemantics:
    return ObjectSemantics(
        affordance=Affordance(),
        geometry={},
        label="test_object",
        entity_id=entity_id,
    )


def _held(
    semantics: ObjectSemantics | None = None,
    *,
    env_mask: torch.Tensor | None = None,
) -> HeldObjectState:
    poses = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    return HeldObjectState(
        semantics=semantics or _semantics(),
        object_to_eef=poses,
        grasp_xpos=poses,
        env_mask=env_mask,
    )


def _dual_motion_generator() -> MotionGenerator:
    robot = Mock()
    robot.device = torch.device("cpu")
    robot.dof = DUAL_ROBOT_DOF
    robot.control_parts = {
        "dual_arm": object(),
        "left_arm": object(),
        "right_arm": object(),
        "left_hand": object(),
        "right_hand": object(),
    }
    robot.cfg = Mock()
    robot.cfg.solver_cfg = {
        "left_arm": Mock(root_link_name="left_root"),
        "right_arm": Mock(root_link_name="right_root"),
    }

    def get_link_pose(
        link_name: str,
        env_ids: list[int] | None = None,
        to_matrix: bool = True,
    ) -> torch.Tensor:
        del to_matrix
        count = NUM_ENVS if env_ids is None else len(env_ids)
        pose = torch.eye(4).repeat(count, 1, 1)
        pose[:, 0, 3] = -1.0 if link_name == "left_root" else 1.0
        return pose

    def get_qpos(name: str | None = None) -> torch.Tensor:
        if name in {"left_arm", "right_arm"}:
            return torch.zeros(NUM_ENVS, ARM_DOF)
        if name == "dual_arm":
            return torch.zeros(NUM_ENVS, DUAL_ARM_DOF)
        if name in {"left_hand", "right_hand"}:
            return torch.zeros(NUM_ENVS, HAND_DOF)
        return torch.zeros(NUM_ENVS, DUAL_ROBOT_DOF)

    def get_joint_ids(name: str | None = None) -> list[int]:
        if name == "left_arm":
            return list(range(ARM_DOF))
        if name == "right_arm":
            return list(range(ARM_DOF, DUAL_ARM_DOF))
        if name == "dual_arm":
            return list(range(DUAL_ARM_DOF))
        if name == "left_hand":
            return list(range(DUAL_ARM_DOF, DUAL_ARM_DOF + HAND_DOF))
        if name == "right_hand":
            return list(range(DUAL_ARM_DOF + HAND_DOF, DUAL_ROBOT_DOF))
        return list(range(DUAL_ROBOT_DOF))

    def compute_ik(
        pose: torch.Tensor | None = None,
        name: str | None = None,
        joint_seed: torch.Tensor | None = None,
        qpos_seed: torch.Tensor | None = None,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seed = joint_seed if joint_seed is not None else qpos_seed
        assert seed is not None
        offset = 0.1 if name == "left_arm" else 0.2
        return torch.ones(seed.shape[0], dtype=torch.bool), seed + offset

    def compute_batch_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        continuous: bool = False,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        results = []
        current_seed = joint_seed
        for index in range(pose.shape[1]):
            sample_seed = current_seed if continuous else joint_seed[:, index]
            result = robot.compute_ik(
                pose=pose[:, index],
                name=name,
                joint_seed=sample_seed,
            )
            results.append(result)
            if continuous:
                valid, qpos = result
                current_seed = torch.where(valid[:, None], qpos, current_seed)
        return (
            torch.stack([valid for valid, _ in results], dim=1),
            torch.stack([qpos for _, qpos in results], dim=1),
        )

    def compute_fk(
        qpos: torch.Tensor | None = None,
        name: str | None = None,
        to_matrix: bool = True,
        env_ids: list[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        count = (
            (NUM_ENVS if env_ids is None else len(env_ids))
            if qpos is None
            else qpos.shape[0]
        )
        if env_ids is not None:
            assert len(env_ids) == count
        return torch.eye(4).repeat(count, 1, 1)

    robot.get_qpos.side_effect = get_qpos
    robot.get_joint_ids.side_effect = get_joint_ids
    robot.get_qvel_limits.side_effect = lambda name=None, joint_ids=None: torch.ones(
        NUM_ENVS,
        len(get_joint_ids(name) if joint_ids is None else joint_ids),
    )
    robot.get_solver.return_value = SimpleNamespace(supports_continuous_batch_ik=False)
    robot.compute_ik.side_effect = compute_ik
    robot.compute_batch_ik.side_effect = compute_batch_ik
    robot.compute_fk.side_effect = compute_fk
    robot.get_link_pose.side_effect = get_link_pose

    generator = object.__new__(MotionGenerator)
    generator.robot = robot
    generator.device = torch.device("cpu")
    generator.planner = Mock()
    generator.planner.cfg.planner_type = "stub"
    generator.planner.collision_world_info = None
    generator.planner.preserve_plan_samples = False
    generator.planner.supports_move_type.return_value = False
    generator.planner.default_plan_options.return_value = PlanOptions()
    generator.planner.with_motion_context.side_effect = (
        lambda options, *, start_qpos, control_part: options
    )
    generator._solve_cartesian_waypoints = Mock(
        wraps=generator._solve_cartesian_waypoints
    )
    return generator


def _dual_context(
    task: TaskState | None = None,
    *,
    scene: SceneSnapshot | None = None,
) -> PlanningContext:
    qpos = torch.zeros(NUM_ENVS, DUAL_ROBOT_DOF)
    return PlanningContext(
        robot=RobotObservation(0.0, qpos, torch.zeros_like(qpos)),
        task=task or TaskState.empty(NUM_ENVS, "cpu"),
        scene=SceneSnapshot.empty() if scene is None else scene,
        env_ids=torch.arange(NUM_ENVS),
        control_dt=CONTROL_DT,
    )


def _dual_binding(
    action: AtomicSkill,
    first_slot: str,
    second_slot: str,
) -> SkillBinding:
    return _ACTION_ENGINES[id(action)].bind_control_parts(
        action.skill_id,
        {
            first_slot: {
                "motion": "left_arm",
                "grasp": "left_hand",
            },
            second_slot: {
                "motion": "right_arm",
                "grasp": "right_hand",
            },
        },
    )


def _stub_dual_arm_grasp_poses(action: AtomicSkill) -> None:
    """Stub the engine's dual-arm grasp service with identity grasp poses."""

    def _sample(obj_poses: torch.Tensor, **_kwargs: object) -> list[dict]:
        arm = {
            "is_success": True,
            "grasp_poses": torch.eye(4, dtype=torch.float32).unsqueeze(0),
            "open_lengths": torch.tensor([0.0], dtype=torch.float32),
            "total_cost": torch.tensor([0.0], dtype=torch.float32),
        }
        return [{"left": arm, "right": arm} for _ in range(obj_poses.shape[0])]

    _GRASP_GENERATORS[id(action)].get_dual_arm_valid_grasp_poses = Mock(
        side_effect=_sample
    )


def _plan_segment_contract_case(case_id: str) -> SkillPlan:
    """Plan one built-in used by the trajectory-segment contract."""
    generator = _motion_generator()
    sample_count = 20

    if case_id == "move_joints":
        action = _bind_action(generator, MoveJoints())
        goal = JointPositionGoal(torch.zeros(ARM_DOF))
        return _plan_action(
            action,
            _invocation(action, goal, sample_count=sample_count),
            _context(),
        )

    if case_id == "move_end_effector":
        action = _bind_action(generator, MoveEndEffector())
        goal = EndEffectorPoseGoal(torch.eye(4))
        return _plan_action(
            action,
            _invocation(action, goal, sample_count=sample_count),
            _context(),
        )

    held_task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": _held()},
    )
    if case_id == "move_held_object":
        action = _bind_action(generator, MoveHeldObject())
        goal = HeldObjectPoseGoal(torch.eye(4))
        return _plan_action(
            action,
            _invocation(action, goal, sample_count=sample_count),
            _context(held_task),
        )

    if case_id == "place":
        action = _bind_action(generator, Place())
        goal = PlaceGoal(torch.eye(4))
        return _plan_action(
            action,
            _invocation(action, goal, sample_count=sample_count),
            _context(held_task),
        )

    if case_id == "assemble":
        action = _bind_action(generator, Place())
        goal = AssembleGoal(
            affordance=AssembleAffordance(
                assemble_to_base_pose=torch.eye(4),
            ),
            base_pose=SceneEntityPose("base"),
        )
        base_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
        scene = SceneSnapshot(
            timestamp=0.0,
            version=0,
            entities={"base": EntityState(base_pose)},
        )
        return _plan_action(
            action,
            _invocation(action, goal, sample_count=sample_count),
            _context(held_task, scene=scene),
        )

    if case_id == "press":
        action = _bind_action(generator, Press())
        goal = PressGoal(
            ObjectSemantics(
                affordance=PressAffordance(
                    press_axis=torch.tensor([1.0, 0.0, 0.0]),
                    press_position=(0.0, 0.0, 0.0),
                ),
                geometry={},
                label="button",
                entity_id="button",
            ),
            torch.eye(4),
        )
        return _plan_action(
            action,
            _invocation(action, goal, sample_count=sample_count),
            _context(),
        )

    if case_id == "push_object":
        action = _bind_action(generator, PushObject())
        object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
        target_pose = object_pose.clone()
        target_pose[:, 1, 3] = 0.1
        scene = SceneSnapshot(
            timestamp=0.0,
            version=0,
            entities={
                "object": EntityState(object_pose),
                "target": EntityState(target_pose),
            },
        )
        goal = PushObjectGoal(
            _semantics(entity_id="object"),
            SceneEntityPose("target"),
        )
        return _plan_action(
            action,
            _invocation(action, goal, sample_count=sample_count),
            _context(scene=scene),
        )

    raise AssertionError(f"Unknown trajectory-segment contract case {case_id!r}.")


def test_builtin_descriptors_expose_strict_goal_types() -> None:
    assert MoveEndEffector.GoalType is EndEffectorPoseGoal
    assert MoveJoints.GoalType is JointPositionGoal
    from embodichain.lab.sim.atomic_skills import (
        ContactGraspGoal,
        ContactPickUpGoal,
        ContactPlaceGoal,
    )

    assert PickUp.GoalType == (GraspGoal, ContactGraspGoal, ContactPickUpGoal)
    assert AxisAlign.GoalType is AxisAlignGoal
    assert MoveHeldObject.GoalType is HeldObjectPoseGoal
    assert Place.GoalType == (PlaceGoal, AssembleGoal, ContactPlaceGoal)
    assert Pour.GoalType is PourGoal
    assert Press.GoalType is PressGoal
    assert PushObject.GoalType is PushObjectGoal
    assert Slide.GoalType is SlideGoal
    assert OpenDoor.GoalType is OpenDoorGoal
    assert Twist.GoalType is TwistGoal
    assert CoordinatedPickment.GoalType is CoordinatedPickGoal
    assert CoordinatedPlacement.GoalType is CoordinatedPlacementGoal
    assert HandOver.GoalType is HandOverGoal


@pytest.mark.parametrize(
    ("case_id", "expected_names"),
    (
        ("move_joints", ("move_joints",)),
        ("move_end_effector", ("move_end_effector",)),
        ("move_held_object", ("transport",)),
        ("place", ("approach", "release", "retract")),
        ("assemble", ("approach", "release", "retract")),
        ("press", ("close", "approach", "contact", "press", "retract")),
        ("push_object", ("close", "approach", "contact", "push", "retract")),
    ),
)
def test_builtin_trajectory_segment_names_and_ranges_are_stable(
    case_id: str,
    expected_names: tuple[str, ...],
) -> None:
    plan = _plan_segment_contract_case(case_id)

    assert plan.success_all
    assert tuple(segment.name for segment in plan.segments) == expected_names
    assert plan.segments[0].start == 0
    assert all(
        previous.stop == current.start
        for previous, current in zip(plan.segments, plan.segments[1:])
    )
    assert plan.segments[-1].stop == plan.commands.frame_count


def test_interaction_primitives_use_motion_centric_skill_ids() -> None:
    assert (Press.skill_id, Slide.skill_id, OpenDoor.skill_id, Twist.skill_id) == (
        "press",
        "slide",
        "open_door",
        "twist",
    )


@pytest.mark.parametrize(
    "options",
    (
        PickUpOptions(),
        AxisAlignOptions(),
        MoveHeldObjectOptions(),
        PlaceOptions(),
        PourOptions(),
        PressOptions(),
        PushObjectOptions(),
        SlideOptions(),
        OpenDoorOptions(),
        TwistOptions(),
        CoordinatedPickmentOptions(),
        CoordinatedPlacementOptions(),
        HandOverOptions(),
    ),
)
def test_skill_options_do_not_contain_embodiment_resources(options: object) -> None:
    field_names = getattr(options, "__dataclass_fields__")

    assert "control_part" not in field_names
    assert not any(name.endswith("_control_part") for name in field_names)
    assert not any(name.endswith("_qpos") for name in field_names)


def test_pose_options_own_late_bound_relative_transforms() -> None:
    relative_pose = torch.eye(4)
    target = SceneEntityPose("target", relative_pose=relative_pose)
    pick_options = PickUpOptions(downstream_object_target_poses=(target,))

    assert target.relative_pose is not None
    target.relative_pose[0, 3] = 9.0

    pick_target = pick_options.downstream_object_target_poses[0]
    assert type(pick_target) is SceneEntityPose
    assert pick_target.relative_pose is not None
    assert pick_target.relative_pose[0, 3].item() == 0.0


def test_joint_position_goal_rejects_unsupported_target_type() -> None:
    with pytest.raises(TypeError, match=r"target must be .* got float"):
        JointPositionGoal(target=1.0)  # type: ignore[arg-type]


def test_joint_position_goal_rejects_empty_named_target() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        JointPositionGoal(target="   ")


@pytest.mark.parametrize(
    "target",
    (
        torch.tensor(1.0),
        torch.empty(0),
        torch.zeros(1, 1, 1, 1),
    ),
)
def test_joint_position_goal_rejects_invalid_tensor_shape(
    target: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match="Tensor target must have shape"):
        JointPositionGoal(target=target)


@pytest.mark.parametrize("planner_dtype", [torch.float32, torch.float64])
def test_move_end_effector_returns_full_robot_timed_plan(
    planner_dtype: torch.dtype,
) -> None:
    generator = _motion_generator()
    generate = generator.generate
    native_results: list[PlanResult] = []

    def generate_with_dtype(*args, **kwargs) -> PlanResult:
        result = generate(*args, **kwargs)
        result = replace(
            result,
            **{
                name: (
                    None
                    if getattr(result, name) is None
                    else getattr(result, name).to(planner_dtype)
                )
                for name in ("positions", "velocities", "accelerations", "dt")
            },
        )
        native_results.append(result)
        return result

    generator.generate = Mock(side_effect=generate_with_dtype)
    action = _bind_action(generator, MoveEndEffector())
    context = _context()
    plan = _plan_action(
        action,
        _invocation(
            action,
            EndEffectorPoseGoal(torch.eye(4)),
            sample_count=10,
        ),
        context,
    )

    assert plan.plan_success.tolist() == [True, True]
    assert plan.commands.frame_count == 10
    assert [target.target_id for target in plan.commands.targets] == ["arm"]
    assert _joint_trajectory(plan).duration.tolist() == pytest.approx([0.15, 0.15])
    assert _joint_trajectory(plan).positions.dtype == context.robot.qpos.dtype
    assert _joint_trajectory(plan).velocities.dtype == context.robot.qpos.dtype
    for result in native_results:
        assert result.positions.dtype == result.dt.dtype == planner_dtype
    assert plan.expected_effects.is_empty


def test_move_joints_uses_binding_and_preserves_uncontrolled_joints() -> None:
    generator = _motion_generator()
    named = {"ready": torch.full((ARM_DOF,), 0.4)}
    action = _bind_action(
        generator,
        MoveJoints(),
        control_profiles={
            "arm": ControlPartCommandProfile.joint_positions(**named),
        },
    )
    qpos = torch.zeros(NUM_ENVS, ROBOT_DOF)
    qpos[:, ARM_DOF:] = 0.7
    context = PlanningContext(
        robot=RobotObservation(0.0, qpos, torch.zeros_like(qpos)),
        task=TaskState.empty(NUM_ENVS, "cpu"),
        scene=SceneSnapshot.empty(),
        env_ids=torch.arange(NUM_ENVS),
        control_dt=CONTROL_DT,
    )

    plan = _plan_action(
        action,
        _invocation(action, JointPositionGoal("ready"), sample_count=8),
        context,
    )

    arm_positions = _joint_command_positions(plan, "arm")
    assert torch.allclose(arm_positions[:, -1], named["ready"])
    assert [target.target_id for target in plan.commands.targets] == ["arm"]


def test_move_joints_uses_park_profile_command_and_preserves_other_joints() -> None:
    """The named park target stays in the embodiment's command profile."""
    generator = _motion_generator()
    target = torch.full((ARM_DOF,), 0.4)
    action = _bind_action(
        generator,
        MoveJoints(),
        control_profiles={
            "arm": ControlPartCommandProfile.joint_positions(**{PARK_COMMAND: target}),
        },
    )
    qpos = torch.zeros(NUM_ENVS, ROBOT_DOF)
    qpos[:, ARM_DOF:] = 0.7
    context = PlanningContext(
        robot=RobotObservation(0.0, qpos, torch.zeros_like(qpos)),
        task=TaskState.empty(NUM_ENVS, "cpu"),
        scene=SceneSnapshot.empty(),
        env_ids=torch.arange(NUM_ENVS),
        control_dt=CONTROL_DT,
    )

    plan = _plan_action(
        action,
        _invocation(action, JointPositionGoal(PARK_COMMAND), sample_count=8),
        context,
    )

    assert torch.allclose(_joint_command_positions(plan, "arm")[:, -1], target)
    assert [target.target_id for target in plan.commands.targets] == ["arm"]
    assert plan.expected_effects.is_empty
    assert MoveJoints.descriptor().agent_visible is True


def test_pick_and_place_declare_effects_without_mutating_context() -> None:
    generator = _motion_generator()
    pick = _bind_action(generator, PickUp())
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    initial = _context(scene=_target_scene(object_pose, timestamp=0.0, version=0))
    semantics = _semantics(entity_id="target")
    grasp = torch.eye(4).repeat(NUM_ENVS, 1, 1)

    pick_plan = _plan_action(
        pick,
        SkillInvocation(
            skill_id="pick_up",
            goal=GraspGoal(semantics=semantics, grasp_xpos=grasp),
            binding=_binding(pick),
        ),
        initial,
    )
    picked_task = pick_plan.expected_effects.apply(initial.task, pick_plan.plan_success)

    assert initial.task.get_held_object("arm") is None
    assert picked_task.get_held_object("arm") is not None

    place = _bind_action(generator, Place())
    picked_context = PlanningContext(
        robot=initial.robot,
        task=picked_task,
        scene=initial.scene,
        env_ids=initial.env_ids,
        control_dt=initial.control_dt,
    )
    place_plan = _plan_action(
        place,
        SkillInvocation(
            skill_id="place",
            goal=PlaceGoal(torch.eye(4)),
            binding=_binding(place),
        ),
        picked_context,
    )
    assert _joint_trajectory(pick_plan).velocities is not None
    assert _joint_trajectory(place_plan).velocities is not None
    placed_task = place_plan.expected_effects.apply(
        picked_task, place_plan.plan_success
    )

    assert picked_task.get_held_object("arm") is not None
    assert placed_task.get_held_object("arm") is None


@pytest.mark.parametrize(
    "invalid_pick_hand",
    [None, [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0]],
)
def test_external_pick_transport_place_assemble_without_native_planning(
    invalid_pick_hand,
) -> None:
    from embodichain.lab.sim.atomic_skills import InstantiatedSkillMotion
    from embodichain.lab.sim.atomic_skills import RecoveryPolicy

    generator = _motion_generator()
    generator.robot.num_instances = 1
    get_qpos = generator.robot.get_qpos.side_effect
    generator.robot.get_qpos.side_effect = lambda name=None: get_qpos(name)[:1]
    generator.robot.get_qpos_limits.return_value = torch.tensor([-2.0, 2.0]).repeat(
        1, ARM_DOF, 1
    )
    generator.robot.get_qvel_limits.side_effect = None
    generator.robot.get_qvel_limits.return_value = torch.full((1, ARM_DOF), 10.0)
    generator.generate = Mock(side_effect=AssertionError("native planner must not run"))
    qpos = torch.zeros(1, ROBOT_DOF)
    context = PlanningContext(
        robot=RobotObservation(timestamp=0.0, qpos=qpos, qvel=torch.zeros_like(qpos)),
        task=TaskState.empty(batch_size=1, device="cpu"),
        scene=SceneSnapshot(
            timestamp=0.0, version=0, entities={"target": EntityState(torch.eye(4))}
        ),
        env_ids=torch.tensor([0]),
        control_dt=CONTROL_DT,
    )

    class Source:
        def __init__(
            self, segments: dict[str, int], hand: list[float], grasp: bool = False
        ):
            self.segments = segments
            self.hand = hand
            self.grasp = grasp

        def instantiate(self, request, current):
            positions = torch.zeros(1, len(self.hand), ROBOT_DOF)
            positions[:, :, ARM_DOF:] = torch.tensor(self.hand)[None, :, None]
            return InstantiatedSkillMotion(
                trajectory=TimedTrajectory.from_uniform_step(
                    positions, env_ids=current.env_ids, step_dt=CONTROL_DT
                ),
                success=torch.ones(1, dtype=torch.bool),
                segment_lengths=self.segments,
                initial_qpos=current.robot.qpos,
                source_id="synthetic",
                source_revision="1",
                unit_id=request.skill_id,
                origin="synthetic_reference",
                grasp_pose=torch.eye(4)[None] if self.grasp else None,
                joint_names=tuple(generator.robot.joint_names),
            )

    pick = _bind_action(generator, PickUp())
    pick_invocation = SkillInvocation(
        skill_id="pick_up",
        goal=GraspGoal(
            semantics=_semantics(entity_id="target"), grasp_xpos=torch.eye(4)
        ),
        binding=_binding(pick),
        skill_options=PickUpOptions(
            lift_height=0.0
        ),  # This fixture tests assembly with stationary FK.
        recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
    )
    if invalid_pick_hand is not None:
        with pytest.raises(ValueError, match="close before lift"):
            _ACTION_ENGINES[id(pick)].plan(
                pick_invocation,
                context,
                nominal_source=Source(
                    {"approach": 2, "close": 2, "lift": 2}, invalid_pick_hand, True
                ),
            )
        generator.generate.assert_not_called()
        return
    pick_plan = _ACTION_ENGINES[id(pick)].plan(
        pick_invocation,
        context,
        nominal_source=Source(
            {"approach": 2, "close": 2, "lift": 2}, [0, 0, 0, 1, 1, 1], True
        ),
    )
    assert pick_plan.plan_success.item()
    assert not pick_plan.replannable
    task = pick_plan.expected_effects.apply(context.task, pick_plan.plan_success)
    held_context = replace(context, task=task)

    move = _bind_action(generator, MoveHeldObject())
    move_plan = _ACTION_ENGINES[id(move)].plan(
        replace(
            _invocation(move, HeldObjectPoseGoal(torch.eye(4))),
            recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
        ),
        held_context,
        nominal_source=Source({"transport": 4}, [1, 1, 1, 1]),
    )
    assert move_plan.plan_success.item()
    assert not move_plan.replannable
    assert not move_plan.requires_effect_verification
    named_invocation = replace(
        _invocation(move, HeldObjectPoseGoal(torch.eye(4), object_id="target")),
        recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
    )
    named_plan = _ACTION_ENGINES[id(move)].plan(
        named_invocation,
        held_context,
        nominal_source=Source({"transport": 4}, [1, 1, 1, 1]),
    )
    assert named_plan.requires_effect_verification
    torch.testing.assert_close(
        named_plan.joint_trajectory.positions, move_plan.joint_trajectory.positions
    )
    unavailable_source = Source({"transport": 4}, [1, 1, 1, 1])
    unavailable_source.instantiate = Mock()
    with pytest.raises(ValueError, match="requires object 'other'"):
        _ACTION_ENGINES[id(move)].plan(
            replace(
                named_invocation,
                goal=HeldObjectPoseGoal(torch.eye(4), object_id="other"),
            ),
            held_context,
            nominal_source=unavailable_source,
        )
    unavailable_source.instantiate.assert_not_called()
    waypoints = torch.eye(4).repeat(1, 2, 1, 1)
    waypoints[:, 0, 0, 3] = 0.1  # Required via pose; final pose alone is insufficient.
    with pytest.raises(ValueError, match="ordered waypoints are unsupported"):
        _ACTION_ENGINES[id(move)].plan(
            replace(
                _invocation(move, HeldObjectPoseGoal(waypoints)),
                recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
            ),
            held_context,
            nominal_source=Source({"transport": 4}, [1, 1, 1, 1]),
        )

    place = _bind_action(generator, Place())
    place_plan = _ACTION_ENGINES[id(place)].plan(
        replace(
            _invocation(place, PlaceGoal(torch.eye(4))),
            skill_options=PlaceOptions(lift_height=0.0),  # Stationary FK fixture.
            recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
        ),
        held_context,
        nominal_source=Source(
            {"approach": 2, "release": 2, "retract": 2}, [1, 1, 1, 0, 0, 0]
        ),
    )
    assert place_plan.plan_success.item()
    assert (
        place_plan.expected_effects.apply(
            task, place_plan.plan_success
        ).get_held_object("arm")
        is None
    )
    generator.generate.assert_not_called()


@pytest.mark.parametrize(
    "retract_z,lift_height,cap,multi_waypoint,accepted,env_id",
    [
        (0.05, 0.1, None, False, False, 0),
        (0.1, 0.1, None, False, True, 0),
        (0.1, 0.1, None, False, True, 1),
        (0.15, 0.1, None, False, True, 0),
        (0.05, 0.1, 0.05, False, True, 0),
        (0.08, 0.1, 0.05, False, False, 0),
        (0.0, 0.1, -0.1, False, True, 0),
        (0.1, 0.1, None, True, False, 0),
    ],
)
def test_external_place_preserves_clearance_and_single_pose_contract(
    retract_z, lift_height, cap, multi_waypoint, accepted, env_id
) -> None:
    from embodichain.lab.sim.atomic_skills import (
        InstantiatedSkillMotion,
        RecoveryPolicy,
    )

    generator = _motion_generator()
    generator.robot.num_instances = env_id + 1
    get_qpos = generator.robot.get_qpos.side_effect
    generator.robot.get_qpos.side_effect = lambda name=None: get_qpos(name)[
        : env_id + 1
    ]
    generator.robot.get_qpos_limits.return_value = torch.tensor([-2.0, 2.0]).repeat(
        env_id + 1, ARM_DOF, 1
    )
    generator.robot.get_qvel_limits.side_effect = None
    generator.robot.get_qvel_limits.return_value = torch.full(
        (env_id + 1, ARM_DOF), 100.0
    )
    generator.generate = Mock(side_effect=AssertionError("native planner must not run"))

    def fk(qpos, **kwargs):
        assert kwargs.get("env_ids", (0,)) == (env_id,)
        pose = torch.eye(4).repeat(qpos.shape[0], 1, 1)
        pose[:, :3, 3] = qpos[:, :3]
        return pose

    generator.robot.compute_fk.side_effect = fk
    qpos = torch.zeros(1, ROBOT_DOF)
    context = PlanningContext(
        robot=RobotObservation(timestamp=0, qpos=qpos, qvel=qpos.clone()),
        task=TaskState(
            batch_size=1,
            device="cpu",
            held_objects={
                "arm": HeldObjectState(
                    semantics=_semantics(),
                    object_to_eef=torch.eye(4)[None],
                    grasp_xpos=torch.eye(4)[None],
                )
            },
        ),
        scene=SceneSnapshot.empty(),
        env_ids=torch.tensor([env_id]),
        control_dt=CONTROL_DT,
    )

    class Source:
        def instantiate(self, request, current):
            positions = torch.zeros(1, 6, ROBOT_DOF)
            positions[0, -1, 2] = retract_z
            positions[:, :, ARM_DOF:] = torch.tensor([1, 1, 1, 0, 0, 0])[None, :, None]
            return InstantiatedSkillMotion(
                trajectory=TimedTrajectory.from_uniform_step(
                    positions, env_ids=current.env_ids, step_dt=CONTROL_DT
                ),
                success=torch.tensor([True]),
                segment_lengths={"approach": 2, "release": 2, "retract": 2},
                initial_qpos=current.robot.qpos,
                source_id="clearance_fixture",
                source_revision="1",
                unit_id="place",
                origin="synthetic_reference",
                joint_names=tuple(generator.robot.joint_names),
            )

    action = _bind_action(generator, Place(), env_ids=(env_id,) if env_id else None)
    goal = torch.eye(4)
    if multi_waypoint:
        goal = goal.repeat(1, 2, 1, 1)
        goal[:, 0, 0, 3] = 0.1
    invocation = replace(
        _invocation(action, PlaceGoal(goal)),
        skill_options=PlaceOptions(lift_height=lift_height, max_approach_retract_z=cap),
        motion_policy=MotionPolicy(acceleration_limit=1000.0),
        recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
    )
    if accepted:
        assert (
            _ACTION_ENGINES[id(action)]
            .plan(invocation, context, nominal_source=Source())
            .plan_success.item()
        )
    else:
        message = "ordered waypoints" if multi_waypoint else "retract clearance"
        with pytest.raises(ValueError, match=message):
            _ACTION_ENGINES[id(action)].plan(
                invocation, context, nominal_source=Source()
            )
    generator.generate.assert_not_called()


@pytest.mark.parametrize(
    "endpoint,accepted",
    [
        ((0.0, 0.0, 0.2), True),
        ((0.0, 0.0, 0.0), False),
        ((0.0, 0.0, 0.1), False),
        ((0.0, -0.2, 0.0), False),  # Local tool Z is not world-up for this grasp.
    ],
)
def test_external_pick_enforces_requested_world_vertical_lift(
    endpoint, accepted
) -> None:
    from embodichain.lab.sim.atomic_skills import (
        InstantiatedSkillMotion,
        RecoveryPolicy,
    )

    generator = _motion_generator()
    generator.robot.num_instances = 1
    get_qpos = generator.robot.get_qpos.side_effect
    generator.robot.get_qpos.side_effect = lambda name=None: get_qpos(name)[:1]
    generator.robot.get_qpos_limits.return_value = torch.tensor([-2.0, 2.0]).repeat(
        1, ARM_DOF, 1
    )
    generator.robot.get_qvel_limits.side_effect = None
    generator.robot.get_qvel_limits.return_value = torch.full((1, ARM_DOF), 100.0)
    generator.generate = Mock(
        side_effect=AssertionError("external lift must not use native planning")
    )
    grasp = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    def fk(qpos, **kwargs):
        pose = grasp[None].repeat(qpos.shape[0], 1, 1)
        pose[:, :3, 3] = qpos[:, :3]
        return pose

    generator.robot.compute_fk.side_effect = fk
    action = _bind_action(generator, PickUp())
    qpos = torch.zeros(1, ROBOT_DOF)
    context = PlanningContext(
        robot=RobotObservation(timestamp=0, qpos=qpos, qvel=qpos.clone()),
        task=TaskState.empty(batch_size=1, device="cpu"),
        scene=SceneSnapshot(
            timestamp=0, version=0, entities={"target": EntityState(torch.eye(4))}
        ),
        env_ids=torch.tensor([0]),
        control_dt=CONTROL_DT,
    )

    class Source:
        def instantiate(self, request, current):
            positions = torch.zeros(1, 6, ROBOT_DOF)
            positions[0, -1, :3] = torch.tensor(endpoint)
            positions[:, :, ARM_DOF:] = torch.tensor([0, 0, 0, 1, 1, 1])[None, :, None]
            return InstantiatedSkillMotion(
                trajectory=TimedTrajectory.from_uniform_step(
                    positions, env_ids=current.env_ids, step_dt=CONTROL_DT
                ),
                success=torch.tensor([True]),
                segment_lengths={"approach": 2, "close": 2, "lift": 2},
                initial_qpos=current.robot.qpos,
                source_id="lift_fixture",
                source_revision="1",
                unit_id="pick",
                origin="synthetic_reference",
                grasp_pose=grasp[None],
                joint_names=tuple(generator.robot.joint_names),
            )

    invocation = SkillInvocation(
        skill_id="pick_up",
        goal=GraspGoal(semantics=_semantics(entity_id="target"), grasp_xpos=grasp),
        binding=_binding(action),
        skill_options=PickUpOptions(lift_height=0.2),
        motion_policy=MotionPolicy(
            acceleration_limit=1000.0
        ),  # Six-sample Cartesian gantry fixture.
        recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
    )
    if accepted:
        plan = _ACTION_ENGINES[id(action)].plan(
            invocation, context, nominal_source=Source()
        )
        assert plan.plan_success.item()
    else:
        with pytest.raises(ValueError, match="required TCP anchor"):
            _ACTION_ENGINES[id(action)].plan(
                invocation, context, nominal_source=Source()
            )
    generator.generate.assert_not_called()


@pytest.mark.parametrize("origin", ["sampled", "validated", "explicit", "fixed"])
@pytest.mark.parametrize("physical_geometry", [False, True])
def test_refined_grasp_calibration_preserves_eef_and_canonical_geometry(
    origin, physical_geometry
) -> None:
    import numpy as np
    from embodichain.lab.sim.atomic_skills._prototype_refinement import (
        _pick_refinement_anchor,
    )
    from embodichain.lab.sim.motion.refinement import MotionRefinementCfg

    generator = _motion_generator()
    generator.robot.num_instances = 1
    generator.robot.compute_ik = Mock(
        return_value=(torch.ones(1, dtype=torch.bool), torch.zeros(1, ARM_DOF))
    )
    action = _bind_action(generator, PickUp())
    calibration = torch.tensor(
        [
            [0.0, -1.0, 0.0, 0.06],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.01],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    vertices = torch.tensor(
        [[x, y, z] for x in (-0.02, 0.02) for y in (-0.04, 0.04) for z in (-0.01, 0.01)]
    )
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(
            mesh_vertices=vertices, mesh_triangles=torch.tensor([[0, 1, 2], [5, 6, 7]])
        ),
        geometry={},
        entity_id="target",
    )

    class NarrowGripper(_StubGraspPoseGenerator):
        def __init__(self):
            ParallelJawGraspPoseGenerator.__init__(
                self,
                model_id="calibrated_fixture",
                max_opening_width=0.05,
                min_opening_width=0.001,
            )

            if physical_geometry:
                from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
                    FixedGripperCollisionGeometry,
                )

                self.collision_geometry = FixedGripperCollisionGeometry(
                    torch.tensor(
                        [[-0.03, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, -0.05]]
                    ),
                    {"grasp_from_tcp": calibration.tolist()},
                )

        def get_valid_grasp_poses(self, **kwargs):
            result = super().get_valid_grasp_poses(**kwargs)
            if physical_geometry:
                return [(poses @ calibration, costs) for poses, costs in result]
            return result

    options = PickUpOptions(
        approach_direction=calibration[:3, 2],
        grasp_frame_to_eef=(
            torch.eye(4) if physical_geometry and origin == "sampled" else calibration
        ),
        fixed_object_to_eef=calibration if origin == "fixed" else None,
    )
    invocation = SkillInvocation(
        skill_id="pick_up",
        goal=GraspGoal(
            semantics=semantics,
            grasp_xpos=calibration if origin == "explicit" else None,
        ),
        binding=_binding(action),
        skill_options=options,
    )
    request = _ACTION_ENGINES[id(action)].resolve(invocation)
    qpos = torch.zeros(1, ROBOT_DOF)
    context = PlanningContext(
        robot=RobotObservation(timestamp=0, qpos=qpos, qvel=qpos.clone()),
        task=TaskState.empty(batch_size=1, device="cpu"),
        scene=SceneSnapshot(
            timestamp=0, version=0, entities={"target": EntityState(torch.eye(4))}
        ),
        env_ids=torch.tensor([0]),
        control_dt=CONTROL_DT,
    )
    hand = NarrowGripper()
    if origin == "validated":
        hand.validated_labels = Mock(
            return_value=(calibration[None], torch.tensor([[0]]), "physical")
        )
        hand.get_valid_grasp_poses = Mock(
            side_effect=AssertionError("unexpected geometric grasp")
        )
        generator.robot.compute_batch_ik = Mock(
            return_value=(
                torch.ones((1, 1), dtype=torch.bool),
                torch.zeros(1, 1, ARM_DOF),
            )
        )
    anchor, _, evidence = _pick_refinement_anchor(
        request,
        context,
        np.eye(4),
        calibration.numpy(),
        MotionRefinementCfg(max_translation_m=0.001, max_rotation_rad=0.01),
        {"hand": hand},
        generator,
    )
    np.testing.assert_allclose(anchor, calibration.numpy(), atol=1e-8)
    if origin == "validated":
        assert (
            hand.validated_labels.call_args.kwargs["pose_adjustment"][
                "grasp_frame_to_eef"
            ]
            == calibration.tolist()
        )
        torch.testing.assert_close(
            generator.robot.compute_batch_ik.call_args.kwargs["pose"],
            calibration[None, None],
        )
        generator.robot.compute_batch_ik.reset_mock()
        with pytest.raises(ValueError, match="no grasp"):
            _pick_refinement_anchor(
                replace(
                    request,
                    skill_options=replace(
                        options, approach_direction=-calibration[:3, 2]
                    ),
                ),
                context,
                np.eye(4),
                calibration.numpy(),
                MotionRefinementCfg(max_translation_m=0.001, max_rotation_rad=0.01),
                {"hand": hand},
                generator,
            )
        generator.robot.compute_batch_ik.assert_not_called()
    else:
        torch.testing.assert_close(
            generator.robot.compute_ik.call_args.args[0], calibration[None]
        )
    assert evidence["object_opening_extent_m"] == pytest.approx(0.04)
    assert evidence["source_grasp_translation_error_m"] < 1e-8


def test_pick_uses_normalized_prototype_and_rejects_moved_fixed_scene() -> None:
    import numpy as np
    from embodichain.data_pipeline.real2sim import (
        JointSpec,
        PhaseAnnotation,
        Real2SimTrajectory,
        build_motion_prototype,
        normalize_trajectory,
    )
    from embodichain.lab.sim.atomic_skills import (
        PrototypeMotionProvider,
        RecoveryPolicy,
    )

    generator = _motion_generator()
    generator.robot.num_instances = 1
    get_qpos = generator.robot.get_qpos.side_effect
    generator.robot.get_qpos.side_effect = lambda name=None: get_qpos(name)[:1]
    generator.robot.get_qpos_limits.return_value = torch.tensor([-2.0, 2.0]).repeat(
        1, ARM_DOF, 1
    )
    generator.robot.get_qvel_limits.side_effect = None
    generator.robot.get_qvel_limits.return_value = torch.full((1, ARM_DOF), 10.0)
    generator.generate = Mock(side_effect=AssertionError("native planner must not run"))
    names = tuple(generator.robot.joint_names)
    source = Real2SimTrajectory(
        source_id="synthetic",
        source_revision="1",
        unit_id="pick",
        skill_id="pick_up",
        origin="synthetic_reference",
        joint_names=names,
        joint_units=("rad",) * len(names),
        qpos=np.zeros((6, len(names))),
        timestamps=np.arange(6) * CONTROL_DT,
        time_unit="s",
        phases=(
            PhaseAnnotation("approach", 0, 2, "free", "object"),
            PhaseAnnotation("close", 2, 4, "contact", "object"),
            PhaseAnnotation("lift", 4, 6, "hold", "gravity"),
        ),
        eef_poses=np.tile([0, 0, 0, 0, 0, 0, 1], (6, 1)),
        world_from_pose_frame=np.eye(4),
        observed_link_to_tcp=np.eye(4),
        object_pose=np.eye(4),
        pose_origin="fk_derived",
        pose_length_unit="m",
        quaternion_order="xyzw",
    )
    prototype = build_motion_prototype(
        normalize_trajectory(
            source,
            joints=tuple(JointSpec(name, "revolute") for name in names),
            control_dt=CONTROL_DT,
        )
    )
    with pytest.raises(ValueError, match="collision validation requires"):
        PrototypeMotionProvider(prototype, object_entity_id="target")
    provider = PrototypeMotionProvider(
        prototype,
        object_entity_id="target",
        gripper_mode="semantic",
        require_collision_validation=False,
    )
    qpos = torch.zeros(1, ROBOT_DOF)
    context = PlanningContext(
        robot=RobotObservation(timestamp=0, qpos=qpos, qvel=torch.zeros_like(qpos)),
        task=TaskState.empty(batch_size=1, device="cpu"),
        scene=SceneSnapshot(
            timestamp=0, version=0, entities={"target": EntityState(torch.eye(4))}
        ),
        env_ids=torch.tensor([0]),
        control_dt=CONTROL_DT,
    )
    action = _bind_action(generator, PickUp())
    invocation = SkillInvocation(
        skill_id="pick_up",
        goal=GraspGoal(
            semantics=_semantics(entity_id="target"), grasp_xpos=torch.eye(4)
        ),
        binding=_binding(action),
        skill_options=PickUpOptions(
            lift_height=0.0
        ),  # Fixed-scene/source mapping fixture.
        recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
    )
    plan = _ACTION_ENGINES[id(action)].plan(
        invocation, context, nominal_source=provider
    )
    assert plan.plan_success.item()
    assert plan.diagnostics.metadata["origin"] == "synthetic_reference"
    assert plan.diagnostics.metadata["qpos_semantics"] == "design_reference"
    assert plan.diagnostics.metadata["collision_evidence"] == "unverified"
    generator.generate.assert_not_called()
    moved = torch.eye(4)
    moved[0, 3] = 0.03
    changed = replace(
        context,
        scene=SceneSnapshot(
            timestamp=0, version=1, entities={"target": EntityState(moved)}
        ),
    )
    with pytest.raises(ValueError, match="Cartesian replanning"):
        _ACTION_ENGINES[id(action)].plan(invocation, changed, nominal_source=provider)

    def fk(qpos, name=None, to_matrix=True):
        pose = torch.eye(4).repeat(qpos.shape[0], 1, 1)
        pose[:, 0, 3] = qpos[:, 0]
        return pose

    def batch_fk(qpos, name=None, to_matrix=True):
        pose = torch.eye(4).repeat(qpos.shape[0], qpos.shape[1], 1, 1)
        pose[:, :, 0, 3] = qpos[:, :, 0]
        return pose

    def ik(pose, joint_seed, name=None, env_ids=None):
        result = joint_seed.clone()
        result[:, 0] = pose[:, 0, 3]
        return torch.ones(1, dtype=torch.bool), result

    generator.robot.compute_fk.side_effect = fk
    generator.robot.compute_batch_fk.side_effect = batch_fk
    generator.robot.compute_ik.side_effect = ik

    def batch_ik(pose, name, joint_seed, **kwargs):
        del name, kwargs
        result = joint_seed.clone()
        result[:, :, 0] = pose[:, :, 0, 3]
        return torch.ones(result.shape[:2], dtype=torch.bool), result

    generator.robot.compute_batch_ik.side_effect = batch_ik
    generator.robot.get_qpos_limits.return_value = torch.tensor([-1.0, 1.0]).repeat(
        1, ARM_DOF, 1
    )
    generator.robot.get_qvel_limits.side_effect = None
    generator.robot.get_qvel_limits.return_value = torch.full((1, ARM_DOF), 10.0)
    connection = torch.zeros(1, 3, ARM_DOF)
    connection[0, :, 0] = torch.tensor([0.0, 0.015, 0.03])
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(1, dtype=torch.bool),
            positions=connection,
            dt=torch.tensor([[0, CONTROL_DT, CONTROL_DT]]),
        )
    )
    spatial = PrototypeMotionProvider(
        prototype,
        object_entity_id="target",
        gripper_mode="semantic",
        authority="eef_pose",
        motion_generator=generator,
        require_collision_validation=False,
    )
    shifted_invocation = SkillInvocation(
        skill_id="pick_up",
        goal=GraspGoal(
            semantics=_semantics(entity_id="target"),
            grasp_xpos=SceneEntityPose("target"),
        ),
        binding=_binding(action),
        skill_options=PickUpOptions(lift_height=0.0),
        motion_policy=MotionPolicy(acceleration_limit=100.0),
        recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
    )
    shifted_plan = _ACTION_ENGINES[id(action)].plan(
        shifted_invocation, changed, nominal_source=spatial
    )
    assert shifted_plan.plan_success.item()
    assert shifted_plan.segment("approach").waypoint_count == 4
    assert shifted_plan.diagnostics.metadata["unit_id"] == "pick"
    assert shifted_plan.diagnostics.metadata["source_sample_offset"] == 2
    assert shifted_plan.diagnostics.metadata["fk_position_error_m"] == pytest.approx(
        0.0
    )

    def redundant_batch_ik(pose, name, joint_seed, **kwargs):
        valid, result = batch_ik(pose, name, joint_seed, **kwargs)
        # Coordinate 1 is an analytic null space of this fixture's TCP FK.
        result[:, :, 1] += torch.arange(result.shape[1]) * 0.005
        return valid, result

    generator.robot.compute_batch_ik.side_effect = redundant_batch_ik
    redundant = _ACTION_ENGINES[id(action)].plan(
        shifted_invocation, changed, nominal_source=spatial
    )
    close = redundant.segment("close")
    positions = redundant.joint_trajectory.positions[
        :, close.start : close.stop, :ARM_DOF
    ]
    torch.testing.assert_close(
        positions, positions[:, :1].expand_as(positions), atol=0, rtol=0
    )
    generator.robot.compute_batch_ik.side_effect = batch_ik
    generator.robot.compute_batch_fk.side_effect = lambda qpos, **kwargs: torch.full(
        (qpos.shape[0], qpos.shape[1], 4, 4), torch.nan
    )
    with pytest.raises(ValueError, match="FK validation is unavailable"):
        _ACTION_ENGINES[id(action)].plan(
            shifted_invocation, changed, nominal_source=spatial
        )
    generator.robot.compute_batch_fk.side_effect = batch_fk
    locked_source = replace(
        source, phases=(replace(source.phases[0], kind="hold"), *source.phases[1:])
    )
    locked_prototype = build_motion_prototype(
        normalize_trajectory(
            locked_source,
            joints=tuple(JointSpec(name, "revolute") for name in names),
            control_dt=CONTROL_DT,
        )
    )
    locked_provider = replace(spatial, prototype=locked_prototype)
    with pytest.raises(
        ValueError, match="connection requires an explicitly free first phase"
    ):
        _ACTION_ENGINES[id(action)].plan(
            shifted_invocation, changed, nominal_source=locked_provider
        )

    with pytest.raises(ValueError, match="explicit authority"):
        PrototypeMotionProvider(
            prototype,
            object_entity_id="target",
            authority="hybrid",
            motion_generator=generator,
        )
    hybrid_source = replace(
        source,
        phases=tuple(
            replace(phase, authority="qpos" if phase.name == "approach" else "eef_pose")
            for phase in source.phases
        ),
    )
    hybrid_prototype = build_motion_prototype(
        normalize_trajectory(
            hybrid_source,
            joints=tuple(JointSpec(name, "revolute") for name in names),
            control_dt=CONTROL_DT,
        )
    )
    hybrid = PrototypeMotionProvider(
        hybrid_prototype,
        object_entity_id="target",
        gripper_mode="semantic",
        authority="hybrid",
        motion_generator=generator,
        require_collision_validation=False,
    )
    with pytest.raises(ValueError, match="does not satisfy the TCP targets"):
        _ACTION_ENGINES[id(action)].plan(
            shifted_invocation, changed, nominal_source=hybrid
        )

    from unittest.mock import patch

    for pose_error_m in (0.0, 0.001):
        # A TCP inside the FK error tube must not trigger entry IK when
        # observed joints already match the recorded qpos phase.
        poses = source.eef_poses.copy()
        poses[:, 0] += pose_error_m
        recorded_prototype = build_motion_prototype(
            normalize_trajectory(
                replace(
                    source,
                    eef_poses=poses,
                    phases=tuple(
                        replace(phase, authority="qpos") for phase in source.phases
                    ),
                ),
                joints=tuple(JointSpec(name, "revolute") for name in names),
                control_dt=CONTROL_DT,
            )
        )
        with (
            patch.object(
                generator,
                "_solve_cartesian_waypoints",
                side_effect=AssertionError("recorded qpos phases must not require IK"),
            ),
            patch.object(
                generator,
                "generate",
                side_effect=AssertionError("recorded entry must not require IK"),
            ),
        ):
            recorded = _ACTION_ENGINES[id(action)].plan(
                invocation,
                context,
                nominal_source=replace(hybrid, prototype=recorded_prototype),
            )
        assert recorded.plan_success.item()
        torch.testing.assert_close(
            recorded.joint_trajectory.positions[:, :, :ARM_DOF],
            torch.zeros(1, 6, ARM_DOF),
        )

    from embodichain.lab.sim.motion.refinement import MotionRefinementCfg

    noisy_poses = np.array(source.eef_poses, copy=True)
    noisy_poses[:, 0] = 0.008
    noisy_prototype = build_motion_prototype(
        normalize_trajectory(
            replace(source, eef_poses=noisy_poses),
            joints=tuple(JointSpec(name, "revolute") for name in names),
            control_dt=CONTROL_DT,
        )
    )
    vertices = torch.tensor(
        [[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01) for z in (-0.01, 0.01)]
    )
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(
            mesh_vertices=vertices, mesh_triangles=torch.tensor([[0, 1, 2], [5, 6, 7]])
        ),
        geometry={},
        entity_id="target",
    )
    refined_invocation = replace(
        shifted_invocation, goal=replace(shifted_invocation.goal, semantics=semantics)
    )
    refined_provider = replace(
        spatial,
        prototype=noisy_prototype,
        refinement=MotionRefinementCfg(smoothing_weight=0),
        grasp_pose_generators=_ACTION_ENGINES[id(action)].grasp_pose_generators,
    )
    repaired = _ACTION_ENGINES[id(action)].plan(
        refined_invocation, changed, nominal_source=refined_provider
    )
    assert repaired.diagnostics.metadata["refinement"][
        "max_translation_m"
    ] == pytest.approx(0.008, abs=1e-6)
    np.testing.assert_allclose(noisy_prototype.unit.world_tcp[:, 0, 3], 0.008)
    confirmed = repaired.expected_effects.apply(
        changed.task, repaired.plan_success
    ).get_held_object("arm")
    torch.testing.assert_close(
        confirmed.object_to_eef, torch.eye(4)[None], atol=1e-5, rtol=0
    )
    sampled_generator = _StubGraspPoseGenerator()

    def geometry_candidates(*, obj_poses, **kwargs):
        del kwargs
        torch.rand(3)  # Legacy candidate generators may consume their torch RNG.
        invalid = obj_poses.clone()
        invalid[:, 0, 3] += 0.008
        return [(torch.cat((invalid, obj_poses)), torch.tensor([float("inf"), 0.0]))]

    sampled_generator.get_valid_grasp_poses = geometry_candidates
    sampling_provider = replace(
        refined_provider,
        grasp_pose_generators={
            key: sampled_generator for key in refined_provider.grasp_pose_generators
        },
    )
    rng = torch.get_rng_state().clone()
    sampled = _ACTION_ENGINES[id(action)].plan(
        replace(
            refined_invocation,
            goal=replace(refined_invocation.goal, grasp_xpos=None),
            skill_options=replace(
                refined_invocation.skill_options,
                approach_direction=torch.tensor([0.0, 0.0, 1.0]),
            ),
        ),
        changed,
        nominal_source=sampling_provider,
    )
    assert (
        sampled.diagnostics.metadata["refinement"]["anchor_origin"] == "affordance_mesh"
    )
    assert sampled.diagnostics.metadata["refinement"][
        "source_grasp_translation_error_m"
    ] == pytest.approx(0.008, abs=1e-6)
    assert torch.equal(torch.get_rng_state(), rng)
    generator.generate.reset_mock()
    with pytest.raises(ValueError, match="correction budgets"):
        _ACTION_ENGINES[id(action)].plan(
            refined_invocation,
            changed,
            nominal_source=replace(
                refined_provider,
                refinement=MotionRefinementCfg(max_translation_m=0.001),
            ),
        )
    generator.generate.assert_not_called()


def test_place_release_alignment_preserves_world_vertical_motion() -> None:
    import numpy as np
    from embodichain.lab.sim.atomic_skills.prototype_source import (
        _align_release_anchor,
    )

    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 2, 3] = [0.1, 0.0, 0.2]
    angle = np.deg2rad(10.0)
    goal = np.eye(4)
    goal[:3, :3] = [
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle), np.cos(angle)],
    ]
    goal[:3, 3] = [0.03, 0.02, 0.07]
    aligned, position, rotation = _align_release_anchor(poses, 1, goal)
    np.testing.assert_allclose(aligned[1], goal, atol=1e-12)
    np.testing.assert_allclose(aligned[2, :3, 3] - aligned[1, :3, 3], [0, 0, 0.2])
    assert position == pytest.approx(np.linalg.norm(goal[:3, 3]))
    assert rotation == pytest.approx(angle)
    goal[0, 0] = -1
    with pytest.raises(ValueError, match="proper rigid"):
        _align_release_anchor(poses, 1, goal)


def test_ik_smoothing_preserves_contact_and_phase_event_derivatives() -> None:
    from embodichain.data_pipeline.real2sim import PhaseAnnotation
    from embodichain.lab.sim.atomic_skills.prototype_source import (
        _smooth_ik_phase_interiors,
    )

    phases = (
        PhaseAnnotation("approach", 0, 12, "free", "object"),
        PhaseAnnotation("close", 12, 18, "contact", "object"),
        PhaseAnnotation("lift", 18, 30, "hold", "gravity"),
    )
    path = torch.zeros(1, 30, 1)
    path[0, 5, 0] = 0.001
    path[0, 23, 0] = 0.001
    smoothed = _smooth_ik_phase_interiors(path, phases)
    for phase in phases:
        assert torch.equal(
            smoothed[:, phase.start : phase.start + 2],
            path[:, phase.start : phase.start + 2],
        )
        assert torch.equal(
            smoothed[:, phase.stop - 2 : phase.stop],
            path[:, phase.stop - 2 : phase.stop],
        )
    assert torch.equal(smoothed[:, 12:18], path[:, 12:18])
    assert torch.equal(smoothed[:, 18:30], path[:, 18:30])
    assert torch.equal(
        _smooth_ik_phase_interiors(path, phases, allowed_phases=frozenset()), path
    )
    feasible = _smooth_ik_phase_interiors(path, phases, allow_hold_for_feasibility=True)
    assert not torch.equal(feasible[:, 18:30], path[:, 18:30])
    assert torch.equal(feasible[:, 12:18], path[:, 12:18])
    assert torch.equal(feasible[:, 18:20], path[:, 18:20])
    assert torch.equal(feasible[:, 28:30], path[:, 28:30])
    before = (path[:, 2:12] - 2 * path[:, 1:11] + path[:, :10]).abs().max()
    after = (smoothed[:, 2:12] - 2 * smoothed[:, 1:11] + smoothed[:, :10]).abs().max()
    assert after < before


@pytest.mark.parametrize("approach_lift_height", [None, 0.0])
def test_place_holds_fully_open_before_retracting_when_configured(
    approach_lift_height: float | None,
) -> None:
    generator = _motion_generator()
    generator.generate = Mock(wraps=generator.generate)
    action = _bind_action(generator, Place())
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": _held()},
    )
    sample_count = 20
    settle_steps = 3
    invocation = SkillInvocation(
        skill_id=action.skill_id,
        goal=PlaceGoal(SceneEntityPose("destination")),
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=sample_count),
        skill_options=PlaceOptions(
            release_settle_steps=settle_steps, approach_lift_height=approach_lift_height
        ),
    )

    destination_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    context = _context(
        task,
        scene=SceneSnapshot(
            timestamp=0.0,
            version=0,
            entities={"destination": EntityState(destination_pose)},
        ),
    )
    plan = _plan_action(action, invocation, context)

    release = plan.segment("release")
    assert plan.scene_dependencies == ("destination",)
    assert plan.scene_dependency_monitor_until == {}
    # A destination shifted by the released object no longer replans the place.
    assert plan.scene_dependency_end_segment == "approach"
    assert plan.commands.frame_count >= sample_count + settle_steps
    assert release.stop - release.start == 5 + settle_steps
    hand_positions = _joint_command_positions(plan, "hand")
    torch.testing.assert_close(
        hand_positions[:, release.stop - settle_steps : release.stop],
        hand_positions[:, release.stop - 1 : release.stop].expand(
            -1,
            settle_steps,
            -1,
        ),
    )
    generator.generate.assert_called_once()
    target_states = generator.generate.call_args.args[0]
    assert len(target_states) == 3
    expected_approach = 0.1 if approach_lift_height is None else 0.0
    assert [state.xpos[0, 2, 3].item() for state in target_states] == pytest.approx(
        [expected_approach, 0.0, 0.1]
    )
    assert generator.generate.call_args.kwargs["options"].sample_count == (
        sample_count - PlaceOptions().hand_interp_steps
    )


def test_place_releases_at_the_declared_visit_instead_of_an_equivalent_pose() -> None:
    generator = _motion_generator()
    dofs = len(generator.robot.get_joint_ids("arm"))
    q = (
        torch.arange(5, dtype=torch.float64)[None, :, None].expand(NUM_ENVS, -1, dofs)
        / 10
    )
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=q,
            dt=torch.tensor([[0.0, 0.1, 0.1, 0.1, 0.1]], dtype=torch.float64).expand(
                NUM_ENVS, -1
            ),
            waypoint_indices=torch.tensor([[1, 3, 4]]).expand(NUM_ENVS, -1),
        )
    )
    action = _bind_action(generator, Place())
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held()})
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="place",
            goal=PlaceGoal(torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(strategy="motion_gen", sample_count=20),
        ),
        _context(task),
    )
    release = plan.segment("release")
    positions = _joint_command_positions(plan, "arm")
    torch.testing.assert_close(
        positions[:, release.start : release.stop],
        q[:, 3:4].float().expand(-1, release.stop - release.start, -1),
    )
    torch.testing.assert_close(positions[:, -1], q[:, -1].float())
    # The first declared visit is inside the approach, away from the release
    # hold. Its velocity target must remain zero after composite assembly.
    velocities = torch.stack(
        [
            command.payload.velocities
            for frame in plan.commands.frames
            for command in frame.commands
            if command.target.control_part == "arm"
        ],
        dim=1,
    )
    arrival = (positions == q[:, 1:2].float()).all(dim=-1)
    assert arrival.any(dim=1).all()
    assert velocities[arrival].count_nonzero() == 0
    moving = (positions[..., 0] > 0.01) & (positions[..., 0] < 0.09)
    assert velocities[moving].abs().min() > 0


def test_place_restores_grasp_pressure_only_for_held_rows() -> None:
    """Measured contact positions must not replace a closing grasp target."""
    action = _bind_action(_motion_generator(), Place())
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": _held(env_mask=torch.tensor([True, False]))},
    )
    context = _context(task)
    observed = torch.tensor([[0.35, 0.45], [0.55, 0.65]])
    context.robot.qpos[:, ARM_DOF:] = observed
    plan = _plan_action(
        action,
        _invocation(action, PlaceGoal(torch.eye(4))),
        context,
    )
    hand = _joint_command_positions(plan, "hand")
    release = plan.segment("release")
    torch.testing.assert_close(hand[0, 0], torch.ones(HAND_DOF))
    torch.testing.assert_close(hand[1, 0], observed[1])
    # The test profile's closing command is 1.0 for both fingers.
    torch.testing.assert_close(hand[0, release.start - 1], torch.ones(HAND_DOF))
    torch.testing.assert_close(
        hand[1, : release.start], observed[1].expand(release.start, -1)
    )
    torch.testing.assert_close(hand[:, -1], torch.zeros(NUM_ENVS, HAND_DOF))
    torch.testing.assert_close(context.robot.qpos[:, ARM_DOF:], observed)


@pytest.mark.parametrize("failed_lift", [False, True])
@pytest.mark.parametrize("sample_count", [9, 20])
def test_pick_cartesian_lift_keeps_pose_path_and_failure_mask(
    failed_lift: bool,
    sample_count: int,
) -> None:
    generator = _motion_generator()
    original_generate = generator.generate
    captured = []

    def generate(states, options=None):
        captured.append((states, options))
        result = original_generate(states, options=options)
        if failed_lift and len(captured) == 2:
            result.success[:] = False
        return result

    generator.generate = generate
    action = _bind_action(generator, PickUp())
    pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    context = _context(scene=_target_scene(pose, timestamp=0.0, version=0))
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pick_up",
            goal=GraspGoal(semantics=_semantics(entity_id="target"), grasp_xpos=pose),
            binding=_binding(action),
            motion_policy=MotionPolicy(strategy="ik_interp", sample_count=sample_count),
            skill_options=PickUpOptions(cartesian_lift=True, lift_height=0.1),
        ),
        context,
    )
    assert len(captured) == 2
    states, options = captured[1]
    assert options.preserve_cartesian_samples and options.is_linear
    targets = torch.stack([state.xpos for state in states], dim=1)
    torch.testing.assert_close(
        targets[..., :2, 3], torch.zeros_like(targets[..., :2, 3])
    )
    torch.testing.assert_close(
        targets[..., :3, :3], torch.eye(3).expand_as(targets[..., :3, :3])
    )
    torch.testing.assert_close(targets[:, -1, 2, 3], torch.full((NUM_ENVS,), 0.1))
    assert plan.plan_success.tolist() == [not failed_lift] * NUM_ENVS
    lift = plan.segment("lift")
    hand = _joint_command_positions(plan, "hand")
    torch.testing.assert_close(
        hand[:, lift.start : lift.stop],
        (torch.zeros_like if failed_lift else torch.ones_like)(
            hand[:, lift.start : lift.stop]
        ),
    )


@pytest.mark.parametrize("cartesian_lift", [False, True])
def test_pick_phase_paths_and_cartesian_lift_require_explicit_choice(
    cartesian_lift, tmp_path
):
    generator = _motion_generator()
    # Fixed-grid planning retains the real authored-velocity-limit check.
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(
        '<robot name="limits">'
        + "".join(f'<link name="link_{i}"/>' for i in range(ROBOT_DOF + 1))
        + "".join(
            f'<joint name="joint_{i}" type="revolute">'
            f'<parent link="link_{i}"/><child link="link_{i + 1}"/>'
            '<axis xyz="0 0 1"/><limit lower="-3" upper="3" velocity="1" effort="1"/></joint>'
            for i in range(ROBOT_DOF)
        )
        + "</robot>"
    )
    generator.robot.cfg.fpath = str(urdf)
    generator.generate = Mock(wraps=generator.generate)
    action = _bind_action(generator, PickUp())
    pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    invocation = SkillInvocation(
        skill_id="pick_up",
        goal=GraspGoal(semantics=_semantics(entity_id="target"), grasp_xpos=pose),
        binding=_binding(action),
        motion_policy=MotionPolicy(
            strategy="ik_interp",
            sample_count=20,
            interpolation_mode="fixed_grid",
            ik_seed_mode="sequential",
            acceleration_limit=None,
            phase_paths={"pre_grasp": "cartesian"},
        ),
        skill_options=PickUpOptions(cartesian_lift=cartesian_lift, lift_height=0.1),
    )
    context = _context(scene=_target_scene(pose, timestamp=0.0, version=0))
    if cartesian_lift:
        with pytest.raises(ValueError, match="cartesian_lift and phase_paths"):
            _plan_action(action, invocation, context)
        generator.generate.assert_not_called()
    else:
        _plan_action(action, invocation, context)
        assert generator.generate.call_args_list[0].kwargs[
            "options"
        ].waypoint_modes == (
            "cartesian",
            "joint",
            "joint",
        )


def test_pick_holds_fully_closed_before_lifting_when_configured() -> None:
    generator = _motion_generator()
    generator.generate = Mock(wraps=generator.generate)
    action = _bind_action(generator, PickUp())
    sample_count = 20
    settle_steps = 3
    invocation = SkillInvocation(
        skill_id=action.skill_id,
        goal=GraspGoal(
            semantics=_semantics(entity_id="target"),
            grasp_xpos=torch.eye(4),
        ),
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=sample_count),
        skill_options=PickUpOptions(grasp_settle_steps=settle_steps),
    )

    context = _context(
        scene=_target_scene(
            torch.eye(4).repeat(NUM_ENVS, 1, 1),
            timestamp=0.0,
            version=0,
        )
    )
    plan = _plan_action(action, invocation, context)

    close = plan.segment("close")
    assert plan.commands.frame_count >= sample_count + settle_steps
    assert close.stop - close.start == 5 + settle_steps
    hand_positions = _joint_command_positions(plan, "hand")
    torch.testing.assert_close(
        hand_positions[:, close.stop - settle_steps : close.stop],
        hand_positions[:, close.stop - 1 : close.stop].expand(
            -1,
            settle_steps,
            -1,
        ),
    )
    generator.generate.assert_called_once()
    target_states = generator.generate.call_args.args[0]
    assert len(target_states) == 3
    assert [state.xpos[0, 2, 3].item() for state in target_states] == pytest.approx(
        [-0.15, 0.0, 0.1]
    )
    assert generator.generate.call_args.kwargs["options"].sample_count == (
        sample_count - PickUpOptions().hand_interp_steps
    )


@pytest.mark.parametrize("contact", [False, True])
def test_pick_combined_motion_gen_preserves_backend_samples_before_split(
    contact,
) -> None:
    from embodichain.lab.sim.atomic_skills import ContactGraspGoal

    sample_count = 20
    backend_sample_count = 6
    generator = _motion_generator()
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=torch.zeros(NUM_ENVS, backend_sample_count, ARM_DOF),
            dt=torch.zeros(NUM_ENVS, backend_sample_count),
        )
    )
    action = _bind_action(generator, PickUp())
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pick_up",
            goal=(
                ContactGraspGoal(torch.eye(4))
                if contact
                else GraspGoal(
                    semantics=_semantics(entity_id="target"),
                    grasp_xpos=torch.eye(4),
                )
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(
                strategy="motion_gen",
                sample_count=sample_count,
            ),
        ),
        _context(scene=_target_scene(object_pose, timestamp=0.0, version=0)),
    )

    generator.generate.assert_called_once()
    motion_options = generator.generate.call_args.kwargs["options"]
    assert motion_options.sample_count is None
    assert motion_options.plan_opts is None
    assert plan.commands.frame_count == sample_count

    if contact:
        assert plan.expected_effects.is_empty
        assert plan.effect_verification.kind == "contact_grasp"


@pytest.mark.parametrize("spacing", [None, 0.03])
def test_pick_approach_waypoints_lie_on_the_pre_grasp_line(
    spacing: float | None,
) -> None:
    """One combined plan visits evenly spaced poses on the straight approach."""
    waypoints = 3
    generator = _motion_generator()
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=torch.zeros(NUM_ENVS, 6, ARM_DOF),
            dt=torch.zeros(NUM_ENVS, 6),
        )
    )
    action = _bind_action(generator, PickUp())
    grasp = torch.eye(4)
    # Pre-grasp follows the realized TCP +Z, including for an oblique grasp.
    grasp[:3, :3] = torch.tensor(
        [[0.8, 0.0, -0.6], [0.0, -1.0, 0.0], [-0.6, 0.0, -0.8]]
    )
    grasp[:3, 3] = torch.tensor([0.4, 0.1, 0.2])

    _plan_action(
        action,
        SkillInvocation(
            skill_id="pick_up",
            goal=GraspGoal(semantics=_semantics(entity_id="target"), grasp_xpos=grasp),
            binding=_binding(action),
            motion_policy=MotionPolicy(strategy="motion_gen", sample_count=20),
            skill_options=PickUpOptions(
                approach_waypoints=waypoints if spacing is None else 0,
                approach_waypoint_spacing=spacing,
                pre_grasp_distance=0.12,
            ),
        ),
        _context(
            scene=_target_scene(
                torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0
            )
        ),
    )

    generator.generate.assert_called_once()
    targets = torch.stack(
        [state.xpos for state in generator.generate.call_args.args[0]]
    )
    assert targets.shape[:2] == (waypoints + 3, NUM_ENVS)
    pre_grasp = grasp[:3, 3] + 0.12 * torch.tensor([0.6, 0.0, 0.8])
    expected = torch.stack(
        [
            torch.lerp(pre_grasp, grasp[:3, 3], i / (waypoints + 1))
            for i in range(waypoints + 2)
        ]
    )
    assert torch.allclose(
        targets[: waypoints + 2, :, :3, 3], expected[:, None], atol=1e-6
    )
    assert torch.equal(targets[waypoints + 1], grasp.expand(NUM_ENVS, -1, -1))
    assert torch.allclose(
        targets[:-1, :, :3, :3], grasp[:3, :3].expand_as(targets[:-1, :, :3, :3])
    )


def test_pick_rejects_negative_approach_waypoints() -> None:
    with pytest.raises(ValueError, match="approach_waypoints"):
        PickUpOptions(approach_waypoints=-1)


@pytest.mark.parametrize("reach", ["clear", "blocked", "excursion"])
def test_pick_checks_the_open_reach_before_intentional_contact(
    monkeypatch, reach
) -> None:
    """A row whose open hand meets the target before closing fails closed."""
    from itertools import product
    from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
        FixedGripperCollisionGeometry,
    )
    from embodichain.lab.sim.motion.planners.curobo.curobo_planner import (
        CuroboPlanOptions,
    )

    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    ids = ("target", "other")
    planner = generator.planner
    planner.collision_world_info = CollisionWorldInfo(
        ids, ids, batch_mode="per_env", supports_updates=True
    )
    planner.default_plan_options.return_value = CuroboPlanOptions()
    planner.with_collision_world.side_effect = lambda options, obstacle_poses: replace(
        options, dynamic_obstacle_poses=dict(obstacle_poses)
    )
    cube = torch.tensor(list(product([-0.003, 0.003], repeat=3)))
    shift = torch.eye(4)
    shift[1, 3] = 0.1
    _GRASP_GENERATORS[id(action)].collision_geometry = FixedGripperCollisionGeometry(
        torch.cat(
            [
                cube + shift[:3, 3] + torch.tensor([delta, 0.0, 0.0])
                for delta in [-0.03, 0.03]
            ]
        ),
        {
            "grasp_from_tcp": shift.tolist(),
            "parts": [{"surface_point_count": 8, "link": link} for link in ("a", "b")],
        },
    )
    semantics = replace(
        _semantics(entity_id="target"),
        affordance=AntipodalAffordance(
            mesh_vertices=cube,
            mesh_triangles=torch.tensor([[0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]]),
        ),
    )
    grasp = torch.eye(4).repeat(2, 1, 1)
    grasp[:, 1, 1] = grasp[:, 2, 2] = -1.0
    grasp[:, 0, 3] = 0.03
    pose = torch.eye(4).repeat(2, 1, 1)
    scene = SceneSnapshot(
        timestamp=0.0,
        version=0,
        entities={key: EntityState(pose) for key in ids},
        collision_entity_ids=ids,
        collision_entity_revisions={key: (0, 0) for key in ids},
    )

    def fk(*, qpos, **kwargs):
        out = grasp[:, None].repeat(1, qpos.size(1), 1, 1)
        out[:, :, :3, 3] = qpos[:, :, :3]
        return out

    generator.robot.compute_batch_fk.side_effect = fk
    paths = []

    def pickup(poses, start, last, policy, options, *args, **kwargs):
        assert not policy.dynamic_obstacle_fallback
        assert not policy.plan_opts.dynamic_obstacle_fallback
        assert policy.plan_opts.disabled_obstacles == ("target",)
        # The TCP descends to pre-grasp (z = 0.06), then inserts and closes.
        full = last[:, None].expand(-1, 24, -1).clone()
        full[:, :, 0] = 0.03
        full[:, :20, 2] = torch.linspace(0.14, 0.06, 20)
        full[:, 20, 2] = 0.03
        full[:, 21:, 2] = 0.0
        success = torch.ones(2, dtype=torch.bool)
        if reach == "blocked":
            # The TCP itself stays clear, but a fingertip crosses the target
            # between two clear commands before the hand reaches pre-grasp.
            full[1, :2, 2] = 0.0
            full[1, :2, 0] = torch.tensor([0.015, 0.045])
        if reach == "excursion":
            # Clear until pre-grasp and exact at both ends, but the open hand
            # leaves the insertion region on the way in.
            full[1, 20, 0] += 0.12
        paths.append(full.clone())
        return success, full, {"approach": 22, "close": 1, "lift": 1}

    monkeypatch.setattr(action, "_get_full_pickup_trajectory", pickup)
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=GraspGoal(semantics, grasp_xpos=grasp),
            binding=_binding(action),
            motion_policy=MotionPolicy(
                strategy="motion_gen",
                sample_count=24,
                exclude_touched_obstacles=True,
                dynamic_obstacle_fallback=True,
            ),
            skill_options=PickUpOptions(
                check_open_hand_reach=True, pre_grasp_distance=0.06
            ),
        ),
        _context(scene=scene),
    )
    assert len(paths) == 1
    assert plan.plan_success.tolist() == [True, reach == "clear"]
    actual = _joint_trajectory(plan).positions
    torch.testing.assert_close(actual[0], paths[0][0])
    if reach == "clear":
        torch.testing.assert_close(actual[1], paths[0][1])


def test_pick_reach_waypoints_lie_on_the_line_to_the_pre_grasp() -> None:
    """One combined plan reaches the pre-grasp through evenly spaced poses."""
    waypoints = 2
    generator = _motion_generator()
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=torch.zeros(NUM_ENVS, 6, ARM_DOF),
            dt=torch.zeros(NUM_ENVS, 6),
        )
    )
    action = _bind_action(generator, PickUp())
    grasp = torch.eye(4)
    grasp[:3, 3] = torch.tensor([0.4, 0.1, 0.2])

    _plan_action(
        action,
        SkillInvocation(
            skill_id="pick_up",
            goal=GraspGoal(semantics=_semantics(entity_id="target"), grasp_xpos=grasp),
            binding=_binding(action),
            motion_policy=MotionPolicy(strategy="motion_gen", sample_count=20),
            skill_options=PickUpOptions(
                reach_waypoints=waypoints,
                approach_direction=torch.tensor([0.0, 0.0, -1.0]),
                pre_grasp_distance=0.12,
            ),
        ),
        _context(
            scene=_target_scene(
                torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0
            )
        ),
    )

    generator.generate.assert_called_once()
    targets = torch.stack(
        [state.xpos for state in generator.generate.call_args.args[0]]
    )
    # Reach keyframes, pre-grasp, grasp and lift; the test robot starts at the origin.
    assert targets.shape[:2] == (waypoints + 3, NUM_ENVS)
    pre_grasp = grasp[:3, 3] - torch.tensor([0.0, 0.0, 0.12])
    expected = torch.stack(
        [pre_grasp * (i + 1) / (waypoints + 1) for i in range(waypoints + 1)]
    )
    assert torch.allclose(
        targets[: waypoints + 1, :, :3, 3], expected[:, None], atol=1e-6
    )
    assert torch.equal(targets[waypoints + 1], grasp.expand(NUM_ENVS, -1, -1))
    with pytest.raises(ValueError, match="reach_waypoints"):
        PickUpOptions(reach_waypoints=-1)
    with pytest.raises(ValueError, match="only by PickUp"):
        AxisAlignOptions(reach_waypoints=1)


@pytest.mark.parametrize("lift_waypoints", [0, 2])
def test_pick_lift_waypoints_rise_vertically_after_the_grasp(
    lift_waypoints: int,
) -> None:
    """Lift poses follow the grasp on world +Z; the close still holds at the grasp."""
    approach_waypoints = 1
    grasp_index = approach_waypoints + 1
    target_count = grasp_index + lift_waypoints + 2
    generator = _motion_generator()
    dofs = len(generator.robot.get_joint_ids("arm"))
    q = (
        torch.arange(target_count + 1, dtype=torch.float64)[None, :, None].expand(
            NUM_ENVS, -1, dofs
        )
        / 10
    )
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=q,
            dt=torch.full((NUM_ENVS, target_count + 1), 0.1, dtype=torch.float64),
            waypoint_indices=torch.arange(1, target_count + 1)[None].expand(
                NUM_ENVS, -1
            ),
        )
    )
    action = _bind_action(generator, PickUp())
    grasp = torch.eye(4)
    grasp[:3, :3] = axis_angle_to_rotation_matrix(torch.tensor([0.0, 0.0, 0.3]))
    grasp[:3, 3] = torch.tensor([0.4, 0.1, 0.2])

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pick_up",
            goal=GraspGoal(semantics=_semantics(entity_id="target"), grasp_xpos=grasp),
            binding=_binding(action),
            motion_policy=MotionPolicy(strategy="motion_gen", sample_count=20),
            skill_options=PickUpOptions(
                approach_waypoints=approach_waypoints,
                lift_waypoints=lift_waypoints,
                lift_height=0.12,
            ),
        ),
        _context(
            scene=_target_scene(
                torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0
            )
        ),
    )

    assert plan.plan_success.tolist() == [True, True]
    generator.generate.assert_called_once()
    targets = torch.stack(
        [state.xpos for state in generator.generate.call_args.args[0]]
    )
    # Pre-grasp, one approach pose and the grasp, then the lift poses.
    assert targets.shape[:2] == (target_count, NUM_ENVS)
    lift = targets[grasp_index:]
    heights = 0.2 + 0.12 * torch.arange(lift_waypoints + 2) / (lift_waypoints + 1)
    expected = grasp[:3, 3].repeat(lift_waypoints + 2, 1)
    expected[:, 2] = heights
    torch.testing.assert_close(
        lift[..., :3, 3], expected[:, None].expand_as(lift[..., :3, 3])
    )
    torch.testing.assert_close(
        lift[..., :3, :3], grasp[:3, :3].expand_as(lift[..., :3, :3])
    )
    # The hand closes at the grasp visit, not at a lift keyframe.
    positions = _joint_command_positions(plan, "arm")
    close = plan.segment("close")
    grasp_qpos = q[:, grasp_index + 1].float()
    torch.testing.assert_close(
        positions[:, close.start : close.stop],
        grasp_qpos[:, None].expand(-1, close.stop - close.start, -1),
    )
    torch.testing.assert_close(positions[:, -1], q[:, -1].float())


def test_pick_failed_candidate_does_not_delay_successful_grasp() -> None:
    positions = (
        torch.arange(4, dtype=torch.float32)[None, :, None].expand(
            NUM_ENVS, -1, ARM_DOF
        )
        * 0.01
    )
    result = PlanResult(
        success=torch.tensor([True, False]),
        positions=positions.clone(),
        dt=torch.tensor(
            [[0.0, CONTROL_DT, CONTROL_DT, CONTROL_DT], [0.0, 2.0, 2.0, 2.0]]
        ),
        waypoint_indices=torch.tensor([[1, 2, 3], [1, -1, -1]]),
    )
    generator = _motion_generator()
    generator.generate = Mock(return_value=result)
    action = _bind_action(generator, PickUp())
    context = _context(
        scene=_target_scene(
            torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0
        )
    )
    invocation = SkillInvocation(
        skill_id="pick_up",
        goal=GraspGoal(
            semantics=_semantics(entity_id="target"), grasp_xpos=torch.eye(4)
        ),
        binding=_binding(action),
        motion_policy=MotionPolicy(strategy="motion_gen", sample_count=20),
    )
    plan = _plan_action(action, invocation, context)
    assert plan.plan_success.tolist() == [True, False]
    assert plan.commands.frame_count == 20
    trajectory = _joint_trajectory(plan)
    torch.testing.assert_close(
        trajectory.positions[1], context.robot.qpos[1:].expand(20, -1)
    )
    torch.testing.assert_close(result.positions, positions)
    assert result.dt[1].sum().item() == 6.0


def test_place_releases_only_exclusively_held_rows() -> None:
    generator = _motion_generator()

    def move_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = move_ik
    action = _bind_action(generator, Place())
    semantics = _semantics()
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={
            "arm": _held(semantics),
            "alternate_arm": _held(
                semantics,
                env_mask=torch.tensor([True, False]),
            ),
        },
    )
    context = _context(task)

    plan = _plan_action(
        action,
        _invocation(action, PlaceGoal(torch.eye(4))),
        context,
    )
    projected = plan.expected_effects.apply(task, plan.plan_success)

    assert plan.plan_success.tolist() == [False, True]
    trajectory = _joint_trajectory(plan)
    assert torch.allclose(
        trajectory.positions[0],
        context.robot.qpos[0].unsqueeze(0).expand(trajectory.waypoint_count, -1),
    )
    primary = projected.get_held_object("arm")
    alternate = projected.get_held_object("alternate_arm")
    assert primary is not None and primary.env_mask.tolist() == [True, False]
    assert alternate is not None and alternate.env_mask.tolist() == [True, False]


def test_move_held_object_uses_exact_projected_attachment_target() -> None:
    generator = _motion_generator()
    generator.generate = Mock(wraps=generator.generate)
    action = _bind_action(generator, MoveHeldObject())
    invocation = _invocation(
        action,
        HeldObjectPoseGoal(torch.eye(4)),
        sample_count=10,
    )
    with pytest.raises(ValueError, match="requires an object held"):
        _plan_action(action, invocation, _context())

    semantics = _semantics()
    held = _held(semantics)
    held.object_to_eef[:, :3, :3] = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    )
    held.object_to_eef[:, 0, 3] = torch.tensor([0.1, 0.2])
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": held},
    )
    invocation = SkillInvocation(
        skill_id="move_held_object",
        goal=HeldObjectPoseGoal(torch.eye(4)),
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=10),
        skill_options=MoveHeldObjectOptions(),
    )

    plan = _plan_action(action, invocation, _context(task))

    assert plan.plan_success.all()
    assert plan.expected_effects.is_empty
    target_states = generator.generate.call_args.args[0]
    assert len(target_states) == 1
    assert torch.allclose(target_states[0].xpos, held.object_to_eef)
    trajectory = _joint_trajectory(plan)
    torch.testing.assert_close(
        trajectory.positions[:, :, ARM_DOF:],
        torch.ones(NUM_ENVS, trajectory.waypoint_count, HAND_DOF),
    )


def test_named_transport_retains_attachment_without_changing_motion() -> None:
    generator = _motion_generator()
    generator.generate = Mock(wraps=generator.generate)
    action = _bind_action(generator, MoveHeldObject())
    held = _held()
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": held})
    context = _context(task)
    original = _plan_action(
        action, _invocation(action, HeldObjectPoseGoal(torch.eye(4))), context
    )
    named = _plan_action(
        action,
        _invocation(
            action, HeldObjectPoseGoal(torch.eye(4), object_id=held.semantics.entity_id)
        ),
        context,
    )
    assert (
        original.expected_effects.is_empty and not original.requires_effect_verification
    )
    assert named.requires_effect_verification
    assert generator.generate.call_count == 2
    torch.testing.assert_close(
        named.joint_trajectory.positions,
        original.joint_trajectory.positions,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        named.joint_trajectory.dt, original.joint_trajectory.dt, atol=0, rtol=0
    )
    retained = named.expected_effects.held_object_updates["arm"]
    assert retained.semantics.entity_id == held.semantics.entity_id
    torch.testing.assert_close(retained.object_to_eef, held.object_to_eef)
    wrong = _invocation(action, HeldObjectPoseGoal(torch.eye(4), object_id="other"))
    generator.generate.reset_mock()
    with pytest.raises(ValueError, match="requires object 'other'"):
        _plan_action(action, wrong, context)
    generator.generate.assert_not_called()


@pytest.mark.parametrize("value", ["", " padded ", 1, False])
def test_named_transport_requires_an_exact_object_identity(value) -> None:
    with pytest.raises(ValueError, match="object_id"):
        HeldObjectPoseGoal(torch.eye(4), object_id=value)


def test_move_held_object_preserves_ordered_object_waypoints() -> None:
    generator = _motion_generator()
    dt = torch.full((NUM_ENVS, 4), CONTROL_DT)
    dt[:, 0] = 0.0
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=torch.zeros(NUM_ENVS, 4, ARM_DOF),
            dt=dt,
        )
    )
    action = _bind_action(generator, MoveHeldObject())
    held = _held()
    held.object_to_eef[:, 0, 3] = torch.tensor([0.03, 0.06])
    grasp_before = held.object_to_eef.clone()
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": held})
    targets = torch.eye(4).repeat(NUM_ENVS, 2, 1, 1)
    targets[:, 0, 2, 3] = 1.3
    targets[:, 1, 2, 3] = 1.3
    targets[:, 1, :3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    before = targets.clone()

    context = _context(task)
    plan = _plan_action(
        action, _invocation(action, HeldObjectPoseGoal(targets)), context
    )

    states = generator.generate.call_args.args[0]
    assert len(states) == 2
    for index, state in enumerate(states):
        torch.testing.assert_close(state.xpos, targets[:, index] @ grasp_before)
    assert plan.expected_effects.is_empty
    torch.testing.assert_close(held.object_to_eef, grasp_before)
    torch.testing.assert_close(targets, before)
    trajectory = _joint_trajectory(plan)
    torch.testing.assert_close(
        trajectory.positions[..., ARM_DOF:],
        torch.ones(NUM_ENVS, trajectory.waypoint_count, HAND_DOF),
    )


@pytest.mark.parametrize("shape", [(NUM_ENVS, 0, 4, 4), (NUM_ENVS + 1, 2, 4, 4)])
def test_move_held_object_rejects_invalid_waypoint_batch(shape) -> None:
    generator = _motion_generator()
    generator.generate = Mock()
    action = _bind_action(generator, MoveHeldObject())
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held()})

    with pytest.raises(ValueError, match="waypoint"):
        _plan_action(
            action,
            _invocation(action, HeldObjectPoseGoal(torch.zeros(shape))),
            _context(task),
        )
    generator.generate.assert_not_called()


def test_move_held_object_yaw_freedom_retains_successful_rows() -> None:
    generator = _motion_generator()
    first = PlanResult(
        success=torch.tensor([True, False]),
        positions=torch.full((NUM_ENVS, 3, ARM_DOF), 0.1),
        dt=torch.tensor([[0.0, CONTROL_DT, CONTROL_DT]]).repeat(NUM_ENVS, 1),
    )
    second = PlanResult(
        success=torch.tensor([False, True]),
        positions=torch.full((NUM_ENVS, 5, ARM_DOF), 0.2),
        dt=torch.tensor([[0.0, CONTROL_DT, CONTROL_DT, CONTROL_DT, CONTROL_DT]]).repeat(
            NUM_ENVS, 1
        ),
    )
    generator.generate = Mock(side_effect=[first, second])
    action = _bind_action(generator, MoveHeldObject())
    held = _held()
    held.object_to_eef[:, 0, 3] = 0.03
    held.object_to_eef[:, :3, :3] = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    grasp_before = held.object_to_eef.clone()
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": held})
    target = torch.eye(4).repeat(NUM_ENVS, 2, 1, 1)
    target[:, :, :3, 3] = torch.tensor([0.1, 0.2, 1.3])
    before = target.clone()

    plan = _plan_action(
        action,
        _invocation(action, HeldObjectPoseGoal(target, world_yaw_free=True)),
        _context(task),
    )

    assert plan.plan_success.tolist() == [True, True]
    assert generator.generate.call_count == 2
    candidates = generator.generate.call_args.args[0]
    torch.testing.assert_close(candidates[0].xpos, before[:, 0] @ grasp_before)
    selected_object_pose = candidates[-1].xpos @ torch.linalg.inv(grasp_before)
    torch.testing.assert_close(selected_object_pose[:, :3, 3], before[:, -1, :3, 3])
    torch.testing.assert_close(selected_object_pose[:, :3, 2], before[:, -1, :3, 2])
    assert not torch.allclose(selected_object_pose[:, :3, :3], before[:, -1, :3, :3])
    trajectory = _joint_trajectory(plan)
    torch.testing.assert_close(
        trajectory.positions[0, :, :ARM_DOF],
        torch.full_like(trajectory.positions[0, :, :ARM_DOF], 0.1),
    )
    torch.testing.assert_close(
        trajectory.positions[1, :, :ARM_DOF],
        torch.full_like(trajectory.positions[1, :, :ARM_DOF], 0.2),
    )
    assert plan.expected_effects.is_empty
    torch.testing.assert_close(target, before)
    torch.testing.assert_close(held.object_to_eef, grasp_before)


@pytest.mark.parametrize("free_yaw, attempts", [(False, 1), (True, 8)])
def test_move_held_object_yaw_search_fails_closed(
    free_yaw: bool, attempts: int
) -> None:
    generator = _motion_generator()
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.zeros(NUM_ENVS, dtype=torch.bool),
            positions=torch.zeros(NUM_ENVS, 3, ARM_DOF),
            dt=torch.tensor([[0.0, CONTROL_DT, CONTROL_DT]]).repeat(NUM_ENVS, 1),
        )
    )
    action = _bind_action(generator, MoveHeldObject())
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held()})
    plan = _plan_action(
        action,
        _invocation(action, HeldObjectPoseGoal(torch.eye(4), world_yaw_free=free_yaw)),
        _context(task),
    )
    assert not plan.plan_success.any()
    assert generator.generate.call_count == attempts
    assert plan.expected_effects.is_empty


def test_move_held_object_yaw_search_accepts_failed_plans_without_positions() -> None:
    generator = _motion_generator()
    generator.generate = Mock(
        return_value=PlanResult(success=torch.zeros(NUM_ENVS, dtype=torch.bool))
    )
    action = _bind_action(generator, MoveHeldObject())
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held()})
    plan = _plan_action(
        action,
        _invocation(action, HeldObjectPoseGoal(torch.eye(4), world_yaw_free=True)),
        _context(task),
    )
    assert not plan.plan_success.any()
    assert generator.generate.call_count == 8


@pytest.mark.parametrize("value", [1, "true", None])
def test_move_held_object_yaw_freedom_requires_boolean(value) -> None:
    with pytest.raises(TypeError, match="boolean"):
        HeldObjectPoseGoal(torch.eye(4), world_yaw_free=value)


def test_pour_rotates_held_object_about_internal_axis_and_returns() -> None:
    generator = _motion_generator()

    def compute_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = compute_ik
    current_eef_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    current_eef_pose[:, 0, 3] = torch.tensor([0.4, 0.7])
    generator.robot.compute_fk.return_value = current_eef_pose
    generator.robot.compute_fk.side_effect = None
    action = _bind_action(generator, Pour())
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([1.0, 0.0, 0.0])),
        geometry={},
        entity_id="pourable-object",
        label="pourable-object",
    )
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": _held(semantics)},
    )
    context = _context(task)
    context.robot.qpos[:, ARM_DOF:] = torch.tensor([[0.3], [0.6]])

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pour",
            goal=PourGoal(),
            binding=_binding(action),
            motion_policy=MotionPolicy(
                sample_count=10,
                velocity_limit=100.0,
                acceleration_limit=1000.0,
            ),
            skill_options=PourOptions(
                rotate_angle=math.pi / 2.0,
                dwell_duration=2.0 / 60.0,
            ),
        ),
        context,
    )

    expected_rotation = axis_angle_to_rotation_matrix(
        torch.tensor([math.pi / 2.0, 0.0, 0.0])
    )
    trajectory = _joint_trajectory(plan)
    solved_poses = _cartesian_targets(generator)
    assert plan.plan_success.tolist() == [True, True]
    assert trajectory.velocities is not None
    assert torch.count_nonzero(trajectory.velocities[:, :, ARM_DOF:]) == 0
    assert trajectory.positions.shape == (NUM_ENVS, 12, ROBOT_DOF)
    assert trajectory.duration.tolist() == pytest.approx([11.0 / 60.0] * NUM_ENVS)
    assert [segment.name for segment in plan.segments] == [
        "pour",
        "dwell",
        "return",
    ]
    assert torch.equal(
        trajectory.positions[:, 4:7, :ARM_DOF],
        trajectory.positions[:, 4:5, :ARM_DOF].expand(-1, 3, -1),
    )
    assert torch.allclose(
        solved_poses[0][:, :3, :3],
        expected_rotation.expand(NUM_ENVS, -1, -1),
        atol=1.0e-6,
    )
    assert torch.allclose(
        solved_poses[0][:, :3, 3],
        current_eef_pose[:, :3, 3],
    )
    assert len(solved_poses) == 2
    assert torch.allclose(solved_poses[1], current_eef_pose, atol=1.0e-6)
    torch.testing.assert_close(
        trajectory.positions[:, :, ARM_DOF:],
        torch.ones(NUM_ENVS, trajectory.waypoint_count, HAND_DOF),
    )
    assert plan.expected_effects.is_empty
    assert context.task is task

    slower = _plan_action(
        action,
        SkillInvocation(
            skill_id="pour",
            goal=PourGoal(),
            binding=_binding(action),
            motion_policy=MotionPolicy(
                sample_count=10,
                velocity_limit=100.0,
                acceleration_limit=1000.0,
            ),
            skill_options=PourOptions(rotation_duration=8.0 / 60.0),
        ),
        context,
    )
    segments = {segment.name: segment.waypoint_count for segment in slower.segments}
    assert segments["pour"] >= 9
    assert segments["return"] >= 8
    slower_arm = _joint_trajectory(slower).positions[:, :, :ARM_DOF]
    pour_end = segments["pour"] - 1
    return_start = segments["pour"] + segments["dwell"]
    return_end = return_start + segments["return"] - 1
    assert not torch.allclose(slower_arm[:, pour_end // 2], slower_arm[:, pour_end])
    assert not torch.allclose(
        slower_arm[:, (return_start + return_end) // 2],
        slower_arm[:, return_end],
    )


def test_pour_reference_preserves_goal_despite_pickup_endpoint_error() -> None:
    generator = _motion_generator()
    reference = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    reference[:, :3, 3] = torch.tensor([[0.4, 0.1, 0.3], [0.7, -0.1, 0.5]])
    observed = reference.clone()
    observed[:, 0, 3] += 0.009
    observed[:, :3, :3] = axis_angle_to_rotation_matrix(torch.tensor([0.0, 0.0, 0.09]))
    generator.robot.compute_fk.return_value = observed
    generator.robot.compute_fk.side_effect = None
    generator.robot.compute_ik.side_effect = lambda pose, name, joint_seed, **kw: (
        torch.ones(NUM_ENVS, dtype=torch.bool),
        joint_seed + 0.1,
    )
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([1.0, 0.0, 0.0])),
        geometry={},
        entity_id="pourable-object",
        label="pourable-object",
    )
    context = _context(
        TaskState(
            batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held(semantics)}
        )
    )
    context.robot.qpos[:, :ARM_DOF] = 0.25
    action = _bind_action(generator, Pour())
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pour",
            goal=PourGoal(reference_object_pose=reference),
            binding=_binding(action),
            motion_policy=MotionPolicy(
                sample_count=10, velocity_limit=100.0, acceleration_limit=1000.0
            ),
            skill_options=PourOptions(rotate_angle=math.pi / 2, dwell_duration=0),
        ),
        context,
    )
    targets = _cartesian_targets(generator)
    expected = reference.clone()
    expected[:, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([math.pi / 2, 0.0, 0.0])
    )
    torch.testing.assert_close(targets[0], expected)
    torch.testing.assert_close(targets[1], reference)
    torch.testing.assert_close(
        _joint_trajectory(plan).positions[:, 0, :ARM_DOF],
        context.robot.qpos[:, :ARM_DOF],
    )
    torch.testing.assert_close(generator.robot.compute_fk.return_value, observed)


def test_pour_rotation_duration_stretches_each_native_batch_row() -> None:
    generator = _motion_generator()
    positions = torch.zeros(NUM_ENVS, 9, ARM_DOF)
    positions[:, :, 0] = torch.tensor(
        [
            [0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0],
        ]
    )
    # Native tilt/return each take 1 s in row 0 and 3 s in row 1.
    intervals = torch.tensor(
        [
            [0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75],
        ]
    )
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=positions,
            dt=intervals,
            waypoint_indices=torch.tensor([[2, 4], [4, 8]]),
        )
    )
    action = _bind_action(generator, Pour())
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([1.0, 0.0, 0.0])),
        geometry={},
        entity_id="cup",
        label="cup",
    )
    task = TaskState(
        batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held(semantics)}
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pour",
            goal=PourGoal(),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=4),
            skill_options=PourOptions(rotation_duration=2.0, dwell_duration=0.0),
        ),
        _context(task),
    )

    assert plan.plan_success.all()
    trajectory = _joint_trajectory(plan).positions[:, :, 0]
    pour_count = plan.segments[0].waypoint_count
    for row, expected_duration in enumerate((2.0, 3.0)):
        first_arrival = torch.isclose(trajectory[row, :pour_count], torch.tensor(1.0))
        arrival_time = first_arrival.nonzero()[0].item() * CONTROL_DT
        assert arrival_time == pytest.approx(expected_duration, abs=CONTROL_DT)
        return_path = trajectory[row, pour_count:]
        return_arrival = torch.isclose(return_path, torch.tensor(0.0)).nonzero()[0]
        assert (return_arrival.item() + 1) * CONTROL_DT == pytest.approx(
            expected_duration, abs=CONTROL_DT
        )


@pytest.mark.parametrize("waypoints", [0, 2])
def test_pour_rotation_waypoints_rotate_in_place_on_both_legs(waypoints: int) -> None:
    """Both legs visit the partial rotations; the pour ends at the poured visit."""
    generator = _motion_generator()
    target_count = 2 * waypoints + 2
    dofs = len(generator.robot.get_joint_ids("arm"))
    q = (
        torch.arange(target_count + 1, dtype=torch.float64)[None, :, None].expand(
            NUM_ENVS, -1, dofs
        )
        / 10
    )
    generator.generate = Mock(
        return_value=PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=q,
            dt=torch.full((NUM_ENVS, target_count + 1), 0.1, dtype=torch.float64),
            waypoint_indices=torch.arange(1, target_count + 1)[None].expand(
                NUM_ENVS, -1
            ),
        )
    )
    current_eef_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    current_eef_pose[:, 0, 3] = torch.tensor([0.4, 0.7])
    generator.robot.compute_fk.return_value = current_eef_pose
    generator.robot.compute_fk.side_effect = None
    action = _bind_action(generator, Pour())
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([1.0, 0.0, 0.0])),
        geometry={},
        entity_id="pourable-object",
        label="pourable-object",
    )
    task = TaskState(
        batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held(semantics)}
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pour",
            goal=PourGoal(),
            binding=_binding(action),
            motion_policy=MotionPolicy(strategy="motion_gen", sample_count=10),
            skill_options=PourOptions(
                rotate_angle=math.pi / 2.0, rotation_waypoints=waypoints
            ),
        ),
        _context(task),
    )

    assert plan.plan_success.tolist() == [True, True]
    generator.generate.assert_called_once()
    targets = [state.xpos for state in generator.generate.call_args.args[0]]
    # Pour through the partial rotations, then return through them in reverse.
    fractions = [*range(1, waypoints + 2), *range(waypoints, -1, -1)]
    assert len(targets) == target_count == len(fractions)
    for pose, fraction in zip(targets, fractions):
        expected = axis_angle_to_rotation_matrix(
            torch.tensor([fraction * math.pi / 2.0 / (waypoints + 1), 0.0, 0.0])
        )
        torch.testing.assert_close(
            pose[:, :3, :3], expected.expand(NUM_ENVS, -1, -1), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(pose[:, :3, 3], current_eef_pose[:, :3, 3])
    # The pour segment ends, and the dwell holds, at the poured visit rather
    # than at the first partial rotation.
    positions = _joint_command_positions(plan, "arm")
    pour, dwell = plan.segment("pour"), plan.segment("dwell")
    poured_qpos = q[:, waypoints + 1].float()
    torch.testing.assert_close(positions[:, pour.stop - 1], poured_qpos)
    torch.testing.assert_close(
        positions[:, dwell.start : dwell.stop],
        poured_qpos[:, None].expand(-1, dwell.stop - dwell.start, -1),
    )
    torch.testing.assert_close(positions[:, -1], q[:, -1].float())


def test_pour_reads_held_state_from_the_bound_logical_resource() -> None:
    """Profile resource IDs need not match native motion control-part names."""
    generator = _motion_generator()
    generator.robot.compute_fk.return_value = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    generator.robot.compute_fk.side_effect = None
    action = _bind_action(generator, Pour())
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([1.0, 0.0, 0.0])),
        geometry={},
        entity_id="pourable-object",
        label="pourable-object",
    )
    logical_resource = "right_manipulator"
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={logical_resource: _held(semantics)},
    )
    direct_binding = _binding(action)
    binding = SkillBinding(
        owner_id=direct_binding.owner_id,
        endpoints=tuple(
            replace(endpoint, task_state_key=logical_resource)
            for endpoint in direct_binding.endpoints
        ),
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pour",
            goal=PourGoal(),
            binding=binding,
            motion_policy=MotionPolicy(sample_count=10),
        ),
        _context(task),
    )

    assert plan.plan_success.all()


def test_engine_compiles_pickup_followed_by_pour() -> None:
    generator = _motion_generator()
    engine = AtomicSkillEngine(
        generator,
        control_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.zeros(HAND_DOF),
                grasp=torch.ones(HAND_DOF),
            )
        },
    )
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([1.0, 0.0, 0.0])),
        geometry={},
        label="pourable-object",
        entity_id="target",
    )
    context = _context(
        scene=_target_scene(
            torch.eye(4).repeat(NUM_ENVS, 1, 1),
            timestamp=0.0,
            version=0,
        )
    )

    compiled = engine.compile(
        (
            engine.make_invocation(
                "pick_up",
                GraspGoal(semantics, grasp_xpos=torch.eye(4)),
                control_parts={
                    "primary": {"motion": "arm", "grasp": "hand"},
                },
                motion_policy=MotionPolicy(sample_count=20),
            ),
            engine.make_invocation(
                "pour",
                PourGoal(),
                control_parts={
                    "primary": {"motion": "arm", "grasp": "hand"},
                },
                motion_policy=MotionPolicy(sample_count=10),
                skill_options=PourOptions(rotate_angle=math.pi / 2.0),
            ),
        ),
        context,
    )

    assert compiled.plan_success.tolist() == [True, True]
    assert [plan.skill_id for plan in compiled.skill_plans] == ["pick_up", "pour"]
    assert compiled.projected_context.get_held_object("arm") is not None


def test_pour_requires_exclusively_held_axis_align_affordance() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, Pour())
    invocation = SkillInvocation(
        skill_id="pour",
        goal=PourGoal(),
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=10),
    )

    with pytest.raises(ValueError, match="run PickUp first"):
        _plan_action(action, invocation, _context())

    invalid_task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": _held(_semantics())},
    )
    with pytest.raises(ValueError, match="AxisAlignAffordance"):
        _plan_action(action, invocation, _context(invalid_task))

    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(),
        geometry={},
        entity_id="shared-pourable-object",
        label="shared-pourable-object",
    )
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={
            "arm": _held(semantics),
            "alternate_arm": _held(
                semantics,
                env_mask=torch.tensor([True, False]),
            ),
        },
    )
    plan = _plan_action(action, invocation, _context(task))

    assert plan.plan_success.tolist() == [False, True]
    trajectory = _joint_trajectory(plan)
    assert torch.allclose(
        trajectory.positions[0],
        _context(task).robot.qpos[0].unsqueeze(0).expand(trajectory.waypoint_count, -1),
    )


def test_pour_options_validate_rotation_and_dwell_duration() -> None:
    assert PourOptions().rotate_angle == pytest.approx(math.pi / 4.0)
    assert PourOptions().dwell_duration == pytest.approx(0.5)
    with pytest.raises(ValueError, match="rotate_angle must be finite"):
        PourOptions(rotate_angle=float("nan"))
    with pytest.raises(ValueError, match="dwell_duration"):
        PourOptions(dwell_duration=-0.1)
    with pytest.raises(ValueError, match="rotation_duration"):
        PourOptions(rotation_duration=0.0)
    with pytest.raises(ValueError, match="max_mouth_height"):
        PourOptions(mouth_height=0.2, max_mouth_height=0.1)
    with pytest.raises(ValueError, match="max_rotation_step"):
        PourOptions(max_rotation_step=math.pi / 2)


@pytest.mark.parametrize("waypoints", [True, -1, 2.0, "2"])
def test_waypoint_options_require_non_negative_integers(waypoints: object) -> None:
    assert PourOptions().rotation_waypoints == 0
    assert AxisAlignOptions().alignment_waypoints == 0
    assert PickUpOptions().lift_waypoints == AxisAlignOptions().lift_waypoints == 0
    assert PickUpOptions().reach_waypoints == HandOverOptions().approach_waypoints == 0
    with pytest.raises(ValueError, match="reach_waypoints"):
        PickUpOptions(reach_waypoints=waypoints)
    with pytest.raises(ValueError, match="approach_waypoints"):
        HandOverOptions(approach_waypoints=waypoints)
    with pytest.raises(ValueError, match="rotation_waypoints"):
        PourOptions(rotation_waypoints=waypoints)
    with pytest.raises(ValueError, match="alignment_waypoints"):
        AxisAlignOptions(alignment_waypoints=waypoints)
    for options_type in (PickUpOptions, AxisAlignOptions):
        with pytest.raises(ValueError, match="lift_waypoints"):
            options_type(lift_waypoints=waypoints)


@pytest.mark.parametrize("inverted_receiver", [False, True])
@pytest.mark.parametrize("rotation_duration", [None, 2.0])
def test_targeted_pour_keeps_mouth_over_receiver_and_body_above_rim(
    inverted_receiver: bool,
    rotation_duration: float | None,
) -> None:
    """Two opposite approach directions share one compensated mouth path."""
    generator = _motion_generator()
    sampled_poses = []

    def plan_geometry(states, options):
        if options.cartesian_path_sampler is not None:
            poses = options.cartesian_path_sampler(torch.linspace(0, 1, 101))
        else:
            poses = torch.stack([state.xpos for state in states], dim=1)
        sampled_poses.extend(poses.unbind(1))
        count = max(2, poses.shape[1] + 1)
        dt = options.start_qpos.new_full((NUM_ENVS, count), CONTROL_DT)
        dt[:, 0] = 0
        return PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=options.start_qpos[:, None].expand(-1, count, -1).clone(),
            dt=dt,
        )

    generator.generate = Mock(side_effect=plan_geometry)
    generator.robot.compute_ik.side_effect = lambda pose, name, joint_seed, **kwargs: (
        torch.ones(NUM_ENVS, dtype=torch.bool),
        joint_seed + 0.1,
    )
    attachment = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    attachment[:, 0, 3] = 0.04
    source = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    source[:, 0, 3] = torch.tensor([0.4, 0.7])
    source[:, 1, 3] = torch.tensor([-0.2, 0.2])
    source[:, 2, 3] = 0.4
    generator.robot.compute_fk.side_effect = None
    generator.robot.compute_fk.return_value = source @ attachment
    vertices = torch.tensor(
        [[x, y, z] for x in (-0.03, 0.03) for y in (-0.03, 0.03) for z in (-0.1, 0.1)]
    )
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(
            internal_axis=torch.tensor([1.0, 0.0, 0.0]),
            mesh_vertices=vertices,
            mesh_triangles=torch.tensor([[0, 1, 2]]),
        ),
        geometry={},
        entity_id="bottle",
        label="bottle",
    )
    held = replace(_held(semantics), object_to_eef=attachment)
    context = _context(
        TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": held})
    )
    receiver = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    receiver[:, 0, 3] = source[:, 0, 3]
    receiver[:, 2, 3] = 0.2
    if inverted_receiver:
        receiver[1, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    context = _context(
        context.task, scene=_target_scene(receiver, timestamp=0, version=1)
    )
    mouth = torch.eye(4)
    mouth[2, 3] = 0.1
    action = _bind_action(generator, Pour())
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pour",
            goal=PourGoal(PourTarget(SceneEntityPose("target"), mouth, 0.04, 0.01)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=80),
            skill_options=PourOptions(
                rotate_angle=math.pi / 3,
                rotation_duration=rotation_duration,
            ),
        ),
        context,
    )
    assert plan.plan_success.tolist() == [True, not inverted_receiver]
    assert plan.scene_dependencies == ("target",)
    if rotation_duration is not None:
        requested = math.ceil(rotation_duration / CONTROL_DT) + 1
        assert (
            sum(
                call.kwargs["options"].sample_count >= requested
                for call in generator.generate.call_args_list
            )
            >= 2
        )
    poses = torch.stack(sampled_poses, dim=1) @ torch.linalg.inv(attachment[:, None])
    mouths = (poses @ mouth)[:, :, :3, 3]
    pouring = poses[:, :, 2, 2] < math.cos(math.radians(50))
    for row, sign in ((0, 1), (1, -1)):
        if row == 1 and inverted_receiver:
            torch.testing.assert_close(
                _joint_trajectory(plan).positions[1],
                context.robot.qpos[1, None].expand(
                    _joint_trajectory(plan).waypoint_count, -1
                ),
            )
            continue
        torch.testing.assert_close(
            mouths[row, pouring[row], :2],
            receiver[row, None, :2, 3].expand(int(pouring[row].sum()), -1),
            atol=1e-5,
            rtol=0,
        )
        # A corner 0.20 m below and 0.03 m beside the mouth reaches its
        # lowest point between angular keyframes. One height must cover the
        # entire tilt, without bobbing as the active AABB corner changes.
        safe_height = 0.025 + math.hypot(0.20, 0.03)
        torch.testing.assert_close(
            mouths[row, :-1, 2] - receiver[row, 2, 3],
            torch.full_like(mouths[row, :-1, 2], safe_height),
            atol=1e-6,
            rtol=0,
        )
        peak = poses[row, :, 2, 2].argmin()
        torch.testing.assert_close(
            poses[row, peak, :3, 2],
            torch.tensor([0.0, sign * 3**0.5 / 2, 0.5]),
            atol=1e-5,
            rtol=0,
        )
    transformed = (
        poses[:, :-1, None, :3, :3] @ vertices[None, None, :, :, None]
    ).squeeze(-1) + poses[:, :-1, None, :3, 3]
    assert bool((transformed[plan.plan_success, ..., 2] >= 0.2 + 0.025 - 1e-5).all())
    torch.testing.assert_close(poses[:, -1], source, atol=1e-6, rtol=0)
    assert [s.name for s in plan.segments] == [
        "prepare",
        "pour",
        "dwell",
        "return",
        "retreat",
    ]
    assert torch.all(
        _joint_trajectory(plan).positions[plan.plan_success, :, ARM_DOF:] == 1
    )


def test_pour_target_owns_frames_and_rejects_invalid_openings() -> None:
    receiver = torch.eye(4)
    mouth = torch.eye(4)
    mouth[2, 3] = 0.1
    target = PourTarget(receiver, mouth, 0.04, 0.01)
    receiver[0, 3] = 1
    mouth[2, 3] = 2
    assert target.receiver_pose[0, 3] == 0
    assert target.source_mouth_pose[2, 3] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="radius"):
        PourTarget(torch.eye(4), torch.eye(4), 0.01, 0.02)
    invalid = torch.eye(4)
    invalid[0, 0] = 2
    with pytest.raises(ValueError, match="proper rotation"):
        PourTarget(invalid, torch.eye(4), 0.04, 0.01)


def test_move_held_object_moves_only_exclusively_held_rows() -> None:
    generator = _motion_generator()

    def move_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del pose, name
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = move_ik
    action = _bind_action(generator, MoveHeldObject())
    semantics = _semantics()
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={
            "arm": _held(semantics),
            "alternate_arm": _held(
                semantics,
                env_mask=torch.tensor([True, False]),
            ),
        },
    )
    context = _context(task)

    plan = _plan_action(
        action,
        _invocation(action, HeldObjectPoseGoal(torch.eye(4))),
        context,
    )

    assert plan.plan_success.tolist() == [False, True]
    trajectory = _joint_trajectory(plan)
    assert torch.allclose(
        trajectory.positions[0],
        context.robot.qpos[0].unsqueeze(0).expand(trajectory.waypoint_count, -1),
    )
    assert not torch.allclose(trajectory.positions[1], context.robot.qpos[1])
    torch.testing.assert_close(
        trajectory.positions[1, :, ARM_DOF:],
        torch.ones(trajectory.waypoint_count, HAND_DOF),
    )


def test_strategy_and_sample_count_are_not_action_config_fields() -> None:
    with pytest.raises(TypeError):
        MoveEndEffectorOptions(strategy="motion_gen")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        MoveJointsOptions(sample_interval=10)  # type: ignore[call-arg]


def test_move_joints_rejects_binding_with_wrong_goal_skill() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, MoveJoints())
    invocation = SkillInvocation(
        skill_id="move_end_effector",
        goal=JointPositionGoal(torch.zeros(ARM_DOF)),
        binding=_binding(action),
    )
    with pytest.raises(ValueError, match="skill_id"):
        action.resolve_request(invocation)


def test_move_joints_rejects_incompatible_goal_at_action_boundary() -> None:
    action = _bind_action(_motion_generator(), MoveJoints())
    invocation = SkillInvocation(
        skill_id="move_joints",
        goal=object(),  # type: ignore[arg-type]
        binding=_binding(action),
    )

    with pytest.raises(TypeError, match="expects goal JointPositionGoal"):
        action.resolve_request(invocation)


def test_builtin_action_validates_resolved_request_once() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, MoveEndEffector())
    validator = Mock(wraps=action.require_goal)
    action.require_goal = validator  # type: ignore[method-assign]

    _plan_action(
        action,
        _invocation(
            action,
            EndEffectorPoseGoal(torch.eye(4)),
        ),
        _context(),
    )

    validator.assert_called_once()


def test_planner_timing_is_preserved_in_simple_action() -> None:
    generator = _motion_generator()
    generator.planner.cfg.planner_type = "toppra"
    generator.planner.supports_move_type.side_effect = (
        lambda move_type: move_type is MoveType.JOINT_MOVE
    )
    generator.planner.plan.return_value = PlanResult(
        success=torch.ones(NUM_ENVS, dtype=torch.bool),
        positions=torch.tensor([0.0, 0.05, 0.15])
        .view(1, 3, 1)
        .expand(NUM_ENVS, -1, ARM_DOF),
        velocities=torch.full((NUM_ENVS, 3, ARM_DOF), 0.5),
        accelerations=torch.zeros(NUM_ENVS, 3, ARM_DOF),
        dt=torch.tensor([[0.0, 0.1, 0.2]]).repeat(NUM_ENVS, 1),
    )
    action = _bind_action(generator, MoveJoints())
    invocation = SkillInvocation(
        skill_id="move_joints",
        goal=JointPositionGoal(torch.ones(ARM_DOF)),
        binding=_binding(action),
        motion_policy=MotionPolicy(strategy="motion_gen", sample_count=3),
    )

    plan = _plan_action(action, invocation, _context())

    trajectory = _joint_trajectory(plan)
    payloads = _joint_command_payloads(plan, "arm")
    assert trajectory.duration.tolist() == pytest.approx([0.3, 0.3])
    assert all(payload.velocities is not None for payload in payloads)
    assert payloads[0].velocities is not None
    assert torch.count_nonzero(payloads[0].velocities) == 0
    payload_velocities = torch.stack(
        [payload.velocities for payload in payloads[1:-1]], dim=1
    )
    torch.testing.assert_close(
        payload_velocities,
        torch.full_like(payload_velocities, 0.5),
    )

    assert torch.count_nonzero(payloads[-1].velocities) == 0


def test_move_end_effector_visits_batched_waypoints_in_order() -> None:
    generator = _motion_generator()

    def compute_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = compute_ik
    waypoints = torch.eye(4).reshape(1, 1, 4, 4).repeat(NUM_ENVS, 2, 1, 1)
    waypoints[:, 0, 0, 3] = 0.1
    waypoints[:, 1, 0, 3] = 0.3

    action = _bind_action(generator, MoveEndEffector())
    plan = _plan_action(
        action,
        _invocation(
            action,
            EndEffectorPoseGoal(waypoints),
            sample_count=9,
        ),
        _context(),
    )

    solved_poses = _cartesian_targets(generator)
    assert plan.plan_success.all()
    assert len(solved_poses) == 2
    assert solved_poses[0][:, 0, 3].tolist() == pytest.approx([0.1, 0.1])
    assert solved_poses[1][:, 0, 3].tolist() == pytest.approx([0.3, 0.3])


def test_move_joints_visits_waypoints_and_rejects_unknown_names() -> None:
    generator = _motion_generator()
    action = _bind_action(
        generator,
        MoveJoints(),
        control_profiles={
            "arm": ControlPartCommandProfile.joint_positions(ready=torch.zeros(ARM_DOF))
        },
    )
    waypoints = torch.stack(
        [
            torch.full((NUM_ENVS, ARM_DOF), 0.3),
            torch.full((NUM_ENVS, ARM_DOF), 0.7),
        ],
        dim=1,
    )

    plan = _plan_action(
        action,
        _invocation(
            action,
            JointPositionGoal(waypoints),
            sample_count=7,
        ),
        _context(),
    )

    arm_positions = _joint_command_positions(plan, "arm")
    assert torch.allclose(arm_positions[:, 3], waypoints[:, 0])
    assert torch.allclose(arm_positions[:, -1], waypoints[:, 1])
    with pytest.raises(KeyError, match="has no command"):
        _plan_action(
            action,
            _invocation(action, JointPositionGoal("missing")),
            _context(),
        )


@pytest.mark.parametrize("per_row_approach", [False, True])
def test_pick_explicit_grasp_bypasses_sampling_and_records_grasp(
    per_row_approach,
) -> None:
    generator = _motion_generator()
    affordance = AntipodalAffordance()
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="explicit-grasp-object",
        entity_id="target",
    )
    grasp = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    grasp[:, 0, 3] = torch.tensor([0.1, 0.2])
    # The second row approaches along world +X; its supplied pose is authoritative.
    grasp[1, :3, :3] = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    action = _bind_action(generator, PickUp())
    grasp_generator = _GRASP_GENERATORS[id(action)]
    grasp_generator.get_valid_grasp_poses = Mock()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, :3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    object_pose[:, 0, 3] = torch.tensor([0.03, 0.07])
    context = _context(
        scene=SceneSnapshot(
            timestamp=0.0,
            version=0,
            entities={
                "target": EntityState(object_pose),
                "downstream": EntityState(torch.eye(4).repeat(NUM_ENVS, 1, 1)),
            },
        )
    )

    request = action.resolve_request(
        SkillInvocation(
            skill_id=action.skill_id,
            goal=GraspGoal(semantics=semantics, grasp_xpos=grasp),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=PickUpOptions(
                downstream_object_target_poses=(SceneEntityPose("downstream"),),
                grasp_commit_fraction=0.6,
                approach_direction=(
                    torch.tensor([[0.0, 0.0, -2.0], [-3.0, 0.0, -3.0]])
                    if per_row_approach
                    else torch.tensor([0.0, 0.0, -1.0])
                ),
            ),
        )
    )
    plan = action.plan(request, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    grasp_generator.get_valid_grasp_poses.assert_not_called()
    held = projected.get_held_object("arm")
    assert held is not None
    assert torch.allclose(held.grasp_xpos, grasp)
    assert torch.allclose(held.object_to_eef, torch.bmm(pose_inv(object_pose), grasp))
    # Downstream targets influence grasp selection only.  They are re-grounded
    # at the next Semantic Call boundary and do not invalidate active pickup.
    assert plan.scene_dependencies == ("target",)
    assert [segment.name for segment in plan.segments] == [
        "approach",
        "close",
        "lift",
    ]
    assert plan.segment("close").stop == plan.segment("lift").start
    assert plan.scene_dependency_monitor_until == {
        "target": math.ceil(plan.segment("approach").stop * 0.6)
    }

    expected_pregrasp = torch.tensor([[0.1, 0.0, -0.15], [0.05, 0.0, 0.0]])
    torch.testing.assert_close(
        _cartesian_targets(generator)[0][:, :3, 3], expected_pregrasp
    )


def test_pick_explicit_batched_object_pose_is_scene_independent() -> None:
    """PickUp accepts one object pose per environment without a scene entity."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    semantics = ObjectSemantics(
        affordance=Affordance(),
        geometry={},
        label="synthetic-object",
        # The identifier is retained for object identity, but no matching
        # entity is present in the explicit-pose planning snapshot.
        entity_id="synthetic-object",
    )
    object_poses = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_poses[:, 0, 3] = torch.tensor((0.15, 0.35))
    grasp_poses = object_poses.clone()
    context = _context(scene=SceneSnapshot.empty())

    plan = _plan_action(
        action,
        _invocation(
            action,
            GraspGoal(
                semantics=semantics,
                object_pose=object_poses,
                grasp_xpos=grasp_poses,
            ),
            sample_count=20,
        ),
        context,
    )

    assert plan.plan_success.all()
    assert plan.scene_dependencies == ()
    assert plan.scene_dependency_monitor_until == {}
    projected = plan.expected_effects.apply(context.task, plan.plan_success)
    held = projected.get_held_object("arm")
    assert held is not None
    # The explicit grasp equals each explicit object pose, so the projected
    # attachment transform must be identity in every environment row.
    assert torch.allclose(
        held.object_to_eef,
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
    )


def test_pick_screens_the_exchange_and_retreat_of_a_following_handover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.lab.sim.atomic_skills.primitives import hand_over
    from embodichain.lab.sim.atomic_skills.primitives.pick_up import (
        HandoverExchangeScreen,
    )

    action = _bind_action(_motion_generator(), PickUp())

    def root(robot, part, env_ids, *, num_envs, device):
        pose = torch.eye(4).repeat(num_envs, 1, 1)
        pose[:, 0, 3] = -0.3 if part == "arm" else 0.3
        return pose

    monkeypatch.setattr(hand_over, "arm_root_link_pose", root)
    reached = []

    def solve(poses, seed, manipulator):
        reached.append(poses[..., :3, 3].clone())
        # Nothing below 0.25 m is reachable.
        return (
            poses[..., 2, 3] >= 0.25,
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = solve
    # One grasp from above (retreat up), one from below (retreat down).
    down, up = torch.eye(4), torch.eye(4)
    down[:3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    down[0, 3] = up[0, 3] = 0.2
    variants = torch.stack((down, up))[None, None].repeat(NUM_ENVS, 1, 1, 1, 1)
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = 0.2
    feasible = action._handover_exchange_feasibility(
        HandoverExchangeScreen(
            receiver_control_part="other_arm",
            minimum_height=torch.tensor(0.3),
            retreat_distance=0.1,
            lift_height=0.1,
        ),
        object_pose,
        torch.matmul(torch.linalg.inv(object_pose)[:, None, None], variants),
        torch.zeros(NUM_ENVS, 1, 2, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        0.1,
    )
    # The exchange is between the two roots (x = 0), 0.3 m high.
    torch.testing.assert_close(
        reached[0][0, 0, 0], torch.tensor([0.0, 0.0, 0.3]), atol=1e-6, rtol=0
    )
    assert feasible.tolist() == [[[True, False]]] * NUM_ENVS


@pytest.mark.parametrize(("lift_height", "feasible"), [(0.0, True), (0.1, False)])
def test_pick_screens_the_rise_that_ends_a_following_handovers_retreat(
    monkeypatch: pytest.MonkeyPatch, lift_height: float, feasible: bool
) -> None:
    from embodichain.lab.sim.atomic_skills.primitives import hand_over
    from embodichain.lab.sim.atomic_skills.primitives.pick_up import (
        HandoverExchangeScreen,
    )

    action = _bind_action(_motion_generator(), PickUp())

    def root(robot, part, env_ids, *, num_envs, device):
        pose = torch.eye(4).repeat(num_envs, 1, 1)
        pose[:, 0, 3] = -0.3 if part == "arm" else 0.3
        return pose

    monkeypatch.setattr(hand_over, "arm_root_link_pose", root)
    reached = []

    def solve(poses, seed, manipulator):
        reached.append(poses[..., 2, 3].clone())
        # Nothing above 0.45 m is reachable.
        return (
            poses[..., 2, 3] <= 0.45 + 1e-6,
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = solve
    # A grasp from above: the source hand retraces up, from 0.3 m to 0.4 m,
    # and then rises by the lift height.
    down = torch.eye(4)
    down[:3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    variants = down[None, None, None].repeat(NUM_ENVS, 1, 1, 1, 1)
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    result = action._handover_exchange_feasibility(
        HandoverExchangeScreen(
            receiver_control_part="other_arm",
            minimum_height=torch.tensor(0.3),
            retreat_distance=0.1,
            lift_height=lift_height,
        ),
        object_pose,
        variants,
        torch.zeros(NUM_ENVS, 1, 1, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        0.1,
    )
    heights = torch.stack([height[0, 0, 0] for height in reached])
    torch.testing.assert_close(
        heights,
        torch.tensor([0.3, 0.3 + 0.1 / 3, 0.3 + 0.2 / 3, 0.4, 0.4, 0.4])
        + torch.tensor([0, 0, 0, 0, 0.5, 1.0]) * lift_height,
        atol=1e-6,
        rtol=0,
    )
    assert result.tolist() == [[[feasible]]] * NUM_ENVS


@pytest.mark.parametrize("toward_arm_roots", [False, True])
def test_pick_screen_accepts_a_hold_reaching_an_exchange_moved_toward_the_arms(
    monkeypatch: pytest.MonkeyPatch, toward_arm_roots: bool
) -> None:
    from embodichain.lab.sim.atomic_skills.primitives import hand_over
    from embodichain.lab.sim.atomic_skills.primitives.pick_up import (
        HandoverExchangeScreen,
    )

    action = _bind_action(_motion_generator(), PickUp())

    def root(robot, part, env_ids, *, num_envs, device):
        pose = torch.eye(4).repeat(num_envs, 1, 1)
        pose[:, 0, 3] = -0.3 if part == "arm" else 0.3
        return pose

    monkeypatch.setattr(hand_over, "arm_root_link_pose", root)

    def solve(poses, seed, manipulator):
        # Only TCPs within 0.25 m of the roots' line are reachable.
        return (
            poses[..., 1, 3] <= 0.25,
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = solve
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 1, 3] = 0.4
    feasible = action._handover_exchange_feasibility(
        HandoverExchangeScreen(
            receiver_control_part="other_arm",
            minimum_height=torch.tensor(0.3),
            retreat_distance=0.1,
            lift_height=0.1,
            toward_arm_roots=toward_arm_roots,
        ),
        object_pose,
        torch.eye(4)[None, None, None].repeat(NUM_ENVS, 1, 1, 1, 1),
        torch.zeros(NUM_ENVS, 1, 1, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        0.1,
    )
    # The exchange lifted at y = 0.4 is out of reach; moved half way to the
    # roots (y = 0.2) it is reached.
    assert feasible.tolist() == [[[toward_arm_roots]]] * NUM_ENVS


@pytest.mark.parametrize("screen", [False, True])
def test_pick_screen_rejects_a_downstream_pose_in_the_planning_world(
    monkeypatch: pytest.MonkeyPatch, screen: bool
) -> None:
    action = _bind_action(_motion_generator(), PickUp())

    def solve(poses, seed, manipulator):
        # Mark each variant's configuration with its index.
        qpos = torch.zeros(*poses.shape[:3], ARM_DOF)
        qpos[..., 0] = torch.arange(poses.shape[2], dtype=torch.float32)
        return torch.ones(poses.shape[:3], dtype=torch.bool), qpos

    action._compute_batch_candidate_ik = solve
    checker = action.motion_generator
    checker.validate_joint_trajectory = Mock(
        side_effect=lambda q, control_part: q[..., 0] < 0.5
    )
    monkeypatch.setattr(
        type(checker),
        "supports_joint_trajectory_validation",
        property(lambda self: True),
    )
    feasible = action._grasp_path_feasibility(
        torch.eye(4).repeat(NUM_ENVS, 1, 2, 1, 1),
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(
            downstream_object_target_poses=(torch.eye(4),),
            screen_downstream_approach=screen,
        ),
        None,
    )
    # The second variant's placement configuration meets the planning world.
    assert feasible.tolist() == [[[True, not screen]]] * NUM_ENVS


@pytest.mark.parametrize("turn", [False, True])
def test_pick_screen_rejects_a_wrist_wrap_into_a_fixed_orientation_insertion(
    turn: bool,
) -> None:
    """Separately reachable insertion ends must not straddle a wrist limit."""
    action = _bind_action(_motion_generator(), PickUp())
    approach, target = torch.eye(4), torch.eye(4)
    approach[2, 3] = 0.1
    if turn:
        # A deliberate reorientation between the two poses may need the wrap.
        target[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0, 0, 1]])

    def solve(poses, seed, manipulator):
        # Variant 1 reaches the approach at +3 rad and the target at -3 rad.
        qpos = torch.zeros(*poses.shape[:3], ARM_DOF)
        inserted = poses[..., 2, 3] < 0.05
        qpos[:, :, 1, -1] = torch.where(inserted[:, :, 1], -3.0, 3.0)
        return torch.ones(poses.shape[:3], dtype=torch.bool), qpos

    action._compute_batch_candidate_ik = solve
    action._collision_free = lambda qpos, manipulator: torch.ones(
        qpos.shape[:-1], dtype=torch.bool
    )
    feasible = action._grasp_path_feasibility(
        torch.eye(4).repeat(NUM_ENVS, 1, 2, 1, 1),
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(
            downstream_object_target_poses=(approach, target),
            screen_downstream_approach=True,
        ),
        None,
    )
    assert feasible.tolist() == [[[True, turn]]] * NUM_ENVS


def test_pick_approach_passes_through_evenly_spaced_poses() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    semantics = ObjectSemantics(
        affordance=Affordance(), geometry={}, label="object", entity_id="target"
    )
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    generator.generate = Mock(wraps=generator.generate)
    _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=GraspGoal(semantics=semantics),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=PickUpOptions(
                fixed_object_to_eef=torch.eye(4),
                pre_grasp_distance=0.15,
                approach_waypoint_spacing=0.05,
            ),
        ),
        _context(scene=_target_scene(object_pose, timestamp=0.0, version=0)),
    )
    targets = generator.generate.call_args.args[0]
    heights = [round(float(target.xpos[0, 2, 3]), 6) for target in targets]
    # With identity TCP the pre-grasp is 15 cm below, along negative Z.
    assert heights[:4] == pytest.approx([-0.15, -0.10, -0.05, 0.0])
    assert len(targets) == 5


@pytest.mark.parametrize(
    ("follow_axis", "least_motion", "variant"),
    [
        (False, False, "closest"),
        (True, False, "closest"),
        (False, True, "original"),
        (False, True, "mirrored"),
    ],
)
def test_pick_fixed_object_to_eef_bypasses_sampling_and_adjustments(
    follow_axis: bool,
    least_motion: bool,
    variant: str,
) -> None:
    """Fixed grasps bypass sampling and can choose their only reachable twin."""
    generator = _motion_generator()
    semantics = ObjectSemantics(
        affordance=Affordance(),
        geometry={},
        label="fixed-grasp-object",
        entity_id="target",
    )
    action = _bind_action(generator, PickUp())
    grasp_generator = _GRASP_GENERATORS[id(action)]
    grasp_generator.get_valid_grasp_poses = Mock()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = torch.tensor([0.03, 0.07])
    if follow_axis:
        object_pose[1, :3, :3] = axis_angle_to_rotation_matrix(
            torch.tensor([0.3, 0.0, 0.0])
        )
    fixed_object_to_eef = torch.tensor(
        (
            (0.0, 1.0, 0.0, 0.04),
            (-1.0, 0.0, 0.0, 0.02),
            (0.0, 0.0, 1.0, 0.03),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    options = PickUpOptions(
        fixed_object_to_eef=fixed_object_to_eef,
        approach_along_grasp_axis=follow_axis,
        prefer_least_joint_motion=least_motion,
        grasp_variant=variant,
        rotate_upright=math.pi / 2.0,
        grasp_frame_to_eef=torch.tensor(
            (
                (0.0, -1.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.05),
                (0.0, 0.0, 0.0, 1.0),
            )
        ),
    )
    owned_transform = options.fixed_object_to_eef.clone()
    fixed_object_to_eef.zero_()
    context = _context(scene=_target_scene(object_pose, timestamp=0.0, version=0))
    generator.generate = Mock(wraps=generator.generate)
    if least_motion:
        # Only the half-turn of this particular fixed calibration is reachable.
        def twin_only(
            poses: torch.Tensor,
            joint_seed: torch.Tensor,
            manipulator: JointPositionTarget,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return poses[..., 1, 0] > 0, torch.zeros(*poses.shape[:-2], ARM_DOF)

        action._compute_batch_candidate_ik = twin_only

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=GraspGoal(semantics=semantics),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=options,
        ),
        context,
    )
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    grasp_generator.get_valid_grasp_poses.assert_not_called()
    held = projected.get_held_object("arm")
    assert held is not None
    if least_motion:
        owned_transform[:3, :2] *= -1
    expected_grasp = torch.matmul(object_pose, owned_transform)
    torch.testing.assert_close(
        generator.generate.call_args.args[0][0].xpos[:, :3, 3],
        expected_grasp[:, :3, 3]
        - options.pre_grasp_distance * expected_grasp[:, :3, 2],
    )
    torch.testing.assert_close(held.grasp_xpos, expected_grasp)
    torch.testing.assert_close(
        held.object_to_eef,
        owned_transform.expand(NUM_ENVS, -1, -1),
    )


@pytest.mark.parametrize("along_axis", [False, True])
def test_sampled_grasp_screen_approaches_along_each_label_axis(
    along_axis: bool,
) -> None:
    action = _bind_action(_motion_generator(), PickUp())
    screened = []

    def solve(poses, seed, manipulator):
        screened.append(poses.clone())
        return (
            torch.ones(poses.shape[:3], dtype=torch.bool),
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = solve
    # A side grasp: the label's TCP +Z points along world +X.
    grasp = torch.eye(4)
    grasp[:3, :3] = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    variants = grasp.repeat(NUM_ENVS, 1, 1, 1, 1)

    # The TCP cone is applied before path IK. Screen one eligible and one
    # ineligible row to check that IK cannot restore a rejected label.
    eligible = torch.tensor([True, False]).reshape(NUM_ENVS, 1, 1)
    result = action._grasp_path_feasibility(
        variants,
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(approach_along_grasp_axis=along_axis, pre_grasp_distance=0.1),
        eligible,
    )
    assert torch.equal(result, eligible)
    torch.testing.assert_close(
        screened[0][0, 0, 0, :3, 3], torch.tensor([-0.1, 0.0, 0.0])
    )


@pytest.mark.parametrize("tolerance,expected", [(None, [1, -1]), (math.pi / 4, [0, 0])])
def test_pick_filters_legacy_provider_labels_by_final_tcp(
    tolerance: float | None, expected: list[int]
) -> None:
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    labels = torch.eye(4).repeat(2, 1, 1)
    # These TCPs deviate by 40 and 0 degrees from the default downward request.
    labels[:, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[math.radians(140), 0.0, 0.0], [math.pi, 0.0, 0.0]])
    )

    def legacy_labels(*args, on_support, pose_adjustment):
        return labels, torch.tensor([[0, 1], [0, -1]]), "legacy-labels"

    _GRASP_GENERATORS[id(action)].validated_labels = legacy_labels
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(), geometry={}, entity_id="target"
    )
    invocation = replace(
        _invocation(action, GraspGoal(semantics=semantics, object_pose=torch.eye(4))),
        skill_options=PickUpOptions(approach_alignment_max_angle=tolerance),
    )
    plan = _plan_action(action, invocation, _context())
    assert plan.plan_success.tolist() == [True, expected[1] >= 0]
    sample = plan.diagnostics.metadata["affordance_sample"]["grasp"]
    assert sample["candidate_ids"] == expected
    pregrasp, grasp = _cartesian_targets(generator)[:2]
    expected_offset = (
        invocation.skill_options.pre_grasp_distance * labels[expected, :3, 2]
    )
    torch.testing.assert_close(
        (grasp[:, :3, 3] - pregrasp[:, :3, 3])[plan.plan_success],
        expected_offset[plan.plan_success],
    )


@pytest.mark.parametrize(
    "requested", [False, True], ids=["policy_direction", "request_direction"]
)
@pytest.mark.parametrize("translated", [False, True])
@pytest.mark.parametrize("twisted", [False, True])
def test_axis_align_plans_two_arm_phases_and_aligns_the_object_axis(
    twisted: bool,
    translated: bool,
    requested: bool,
) -> None:
    generator = _motion_generator()
    generator.generate = Mock(wraps=generator.generate)

    def compute_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = compute_ik
    action = _bind_action(generator, AxisAlign())
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([0.0, 0.0, 1.0])),
        geometry={},
        label="axis-object",
        entity_id="target",
    )
    scene = _target_scene(object_pose, timestamp=0.0, version=0)
    context = _context(
        scene=replace(
            scene,
            entities={
                **scene.entities,
                "grasp_target": EntityState(torch.eye(4).repeat(NUM_ENVS, 1, 1)),
            },
        )
    )
    original_task = context.task

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="axis_align",
            goal=AxisAlignGoal(
                semantics=semantics,
                grasp_xpos=SceneEntityPose("grasp_target"),
                # A direction in the request overrides the policy's default.
                target_axis=torch.tensor([1.0, 0.0, 0.0]) if requested else None,
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=AxisAlignOptions(
                target_axis=torch.tensor([0.0, 0.0, 1.0] if requested else [1.0, 0, 0]),
                alignment_twist_rad=(
                    torch.tensor([0.0, math.pi / 2]) if twisted else 0.0
                ),
                alignment_offset_m=(
                    torch.tensor([[0.07, -0.03, 0.02], [-0.08, 0.04, 0.0]])
                    if translated
                    else torch.zeros(3)
                ),
                lift_height=0.1,
                approach_direction=(
                    torch.tensor([[0.0, 0.0, -2.0], [-3.0, 0.0, -3.0]])
                    if translated
                    else torch.tensor([0.0, 0.0, -1.0])
                ),
            ),
        ),
        context,
    )

    trajectory = _joint_trajectory(plan)
    solved_poses = _cartesian_targets(generator)
    assert plan.plan_success.tolist() == [True, True]
    assert trajectory.positions.shape == (NUM_ENVS, 20, ROBOT_DOF)
    assert torch.equal(trajectory.env_ids, context.env_ids)
    assert trajectory.duration.tolist() == pytest.approx([19.0 / 60.0] * NUM_ENVS)
    assert [segment.name for segment in plan.segments] == [
        "approach",
        "close",
        "manipulate",
    ]
    assert generator.generate.call_count == 2
    assert len(solved_poses) == 4
    expected_pregrasp = torch.tensor([0.0, 0.0, -0.15]).expand(NUM_ENVS, -1)
    torch.testing.assert_close(solved_poses[0][:, :3, 3], expected_pregrasp)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)
    held = projected.get_held_object("arm")
    assert held is not None
    assert held.semantics.entity_id == semantics.entity_id
    torch.testing.assert_close(held.object_to_eef, object_pose)
    torch.testing.assert_close(held.grasp_xpos, solved_poses[-1])
    assert context.task is original_task
    assert plan.scene_dependencies == ("grasp_target", "target")
    assert plan.scene_dependency_monitor_until == {"target": plan.segments[0].stop}
    final_object_rotation = solved_poses[-1][:, :3, :3]
    final_world_axis = torch.matmul(
        final_object_rotation,
        torch.tensor([0.0, 0.0, 1.0]),
    )
    assert torch.allclose(
        final_world_axis,
        torch.tensor([1.0, 0.0, 0.0]).expand(NUM_ENVS, -1),
        atol=1.0e-6,
    )
    expected_centres = torch.tensor(
        [[0.07, -0.03, 0.12], [-0.08, 0.04, 0.1]]
        if translated
        else [[0.0, 0.0, 0.1], [0.0, 0.0, 0.1]]
    )
    torch.testing.assert_close(solved_poses[-1][:, :3, 3], expected_centres)
    expected_x = torch.tensor(
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0] if twisted else [0.0, 0.0, -1.0]]
    )
    torch.testing.assert_close(
        final_object_rotation[:, :, 0], expected_x, atol=1e-6, rtol=0
    )
    assert torch.all(trajectory.positions[:, -1, ARM_DOF:] == 1.0)


def test_axis_align_approach_waypoints_follow_the_pre_grasp_line() -> None:
    """The open-hand phase visits straight-line poses before the grasp."""
    generator = _motion_generator()

    def compute_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = compute_ik
    action = _bind_action(generator, AxisAlign())
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([0.0, 0.0, 1.0])),
        geometry={},
        label="axis-object",
        entity_id="target",
    )
    scene = _target_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0)
    context = _context(
        scene=replace(
            scene,
            entities={
                **scene.entities,
                "grasp_target": EntityState(torch.eye(4).repeat(NUM_ENVS, 1, 1)),
            },
        )
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="axis_align",
            goal=AxisAlignGoal(
                semantics=semantics, grasp_xpos=SceneEntityPose("grasp_target")
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=AxisAlignOptions(
                target_axis=torch.tensor([1.0, 0.0, 0.0]),
                approach_waypoints=2,
                lift_height=0.1,
            ),
        ),
        context,
    )

    solved_poses = _cartesian_targets(generator)
    assert plan.plan_success.tolist() == [True, True]
    # Pre-grasp, two line poses and the grasp, then lift and alignment.
    assert len(solved_poses) == 6
    heights = torch.stack([pose[:, 2, 3] for pose in solved_poses[:4]])
    torch.testing.assert_close(
        heights, torch.tensor([-0.15, -0.10, -0.05, 0.0])[:, None].expand(-1, NUM_ENVS)
    )
    for pose in solved_poses[:4]:
        torch.testing.assert_close(pose[:, :2, 3], torch.zeros(NUM_ENVS, 2))


@pytest.mark.parametrize("lift_waypoints", [0, 2])
@pytest.mark.parametrize("waypoints", [0, 2])
def test_axis_align_lift_and_alignment_waypoints_keep_the_held_path(
    waypoints: int, lift_waypoints: int
) -> None:
    """The held phase rises vertically, then rotates in place to the aligned pose."""
    generator = _motion_generator()
    generator.generate = Mock(wraps=generator.generate)

    def compute_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = compute_ik
    action = _bind_action(generator, AxisAlign())
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([0.0, 0.0, 1.0])),
        geometry={},
        label="axis-object",
        entity_id="target",
    )
    context = _context(
        scene=_target_scene(
            torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0
        )
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="axis_align",
            goal=AxisAlignGoal(semantics=semantics, grasp_xpos=torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=AxisAlignOptions(
                target_axis=torch.tensor([1.0, 0.0, 0.0]),
                alignment_waypoints=waypoints,
                lift_waypoints=lift_waypoints,
                lift_height=0.1,
            ),
        ),
        context,
    )

    solved_poses = _cartesian_targets(generator)
    assert plan.plan_success.tolist() == [True, True]
    assert generator.generate.call_count == 2
    # Pre-grasp and grasp, then lift keyframes, lift, rotation keyframes and
    # alignment.
    assert len(solved_poses) == 4 + lift_waypoints + waypoints
    for index, pose in enumerate(solved_poses[2 : 2 + lift_waypoints], start=1):
        height = 0.1 * index / (lift_waypoints + 1)
        torch.testing.assert_close(
            pose[:, :3, 3], torch.tensor([0.0, 0.0, height]).expand(NUM_ENVS, -1)
        )
        torch.testing.assert_close(
            pose[:, :3, :3], torch.eye(3).expand(NUM_ENVS, -1, -1)
        )
    held_poses = solved_poses[2 + lift_waypoints :]
    angles = torch.arange(waypoints + 2) * (math.pi / 2) / (waypoints + 1)
    for pose, angle in zip(held_poses, angles.tolist()):
        torch.testing.assert_close(
            pose[:, :3, 3], torch.tensor([0.0, 0.0, 0.1]).expand(NUM_ENVS, -1)
        )
        torch.testing.assert_close(
            pose[:, :3, 2],
            torch.tensor([math.sin(angle), 0.0, math.cos(angle)]).expand(NUM_ENVS, -1),
            atol=1e-6,
            rtol=0,
        )
    held = plan.expected_effects.apply(context.task, plan.plan_success).get_held_object(
        "arm"
    )
    assert held is not None
    torch.testing.assert_close(held.grasp_xpos, solved_poses[-1])


@pytest.mark.parametrize(
    ("physical", "approach", "expected_success"),
    [
        (False, (0.0, -1.0, 0.0), True),
        (True, (0.0, 0.0, 1.0), True),
        (False, (0.0, 0.0, 1.0), False),
    ],
)
def test_axis_align_upright_uses_exact_physical_label_or_geometric_pre_rotation(
    physical: bool, approach: tuple[float, float, float], expected_success: bool
) -> None:
    generator = _motion_generator()

    def compute_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones(NUM_ENVS, dtype=torch.bool), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = compute_ik
    action = _bind_action(generator, AxisAlign())
    parallel_grasp = torch.eye(4)
    perpendicular_grasp = torch.eye(4)
    perpendicular_grasp[:3, :3] = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    )
    candidates = torch.stack([parallel_grasp, perpendicular_grasp])
    affordance = AxisAlignAffordance(internal_axis=torch.tensor([1.0, 0.0, 0.0]))
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (candidates.clone(), torch.tensor([0.0, 10.0])) for _ in range(NUM_ENVS)
        ]
    )
    if physical:
        _GRASP_GENERATORS[id(action)].validated_labels = Mock(
            return_value=(
                candidates,
                torch.arange(2).expand(NUM_ENVS, -1),
                "validated-axis",
            )
        )
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="upright-axis-object",
        entity_id="target",
    )
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="axis_align",
            goal=AxisAlignGoal(semantics=semantics),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=AxisAlignOptions(
                approach_direction=torch.tensor(approach),
                target_axis=torch.tensor([0.0, 0.0, 1.0]),
            ),
        ),
        _context(scene=_target_scene(object_pose, timestamp=0.0, version=0)),
    )

    assert plan.plan_success.tolist() == [expected_success] * NUM_ENVS
    if not expected_success:
        # The initially aligned geometric TCP exceeds 20° after the upright bias.
        return
    solved_poses = _cartesian_targets(generator)
    expected_rotation = (
        axis_angle_to_rotation_matrix(torch.tensor([0.0, math.pi / 4.0, 0.0]))
        @ perpendicular_grasp[:3, :3]
    )
    if physical:
        assert plan.diagnostics.metadata["affordance_sample"]["grasp"][
            "candidate_ids"
        ] == [0, 0]
        expected_rotation = parallel_grasp[:3, :3]
    assert torch.allclose(
        solved_poses[1][:, :3, :3],
        expected_rotation.expand(NUM_ENVS, -1, -1),
        atol=1.0e-6,
    )


def test_axis_align_retries_a_validated_side_after_alignment_planning_fails() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, AxisAlign())
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, :3, :2] *= -1
    generator.robot.compute_fk.side_effect = None
    generator.robot.compute_fk.return_value = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    _GRASP_GENERATORS[id(action)].validated_labels = Mock(
        return_value=(poses, torch.tensor([[[0, 1]], [[0, 1]]]), "paired-axis")
    )

    # All four endpoint IK checks pass. The planner for the final manipulation
    # phase can only connect the second environment on its half-turn side.
    def plan_phase(
        targets: torch.Tensor,
        start: torch.Tensor,
        manipulator: JointPositionTarget,
        request: object,
        count: int,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        reachable = torch.ones(NUM_ENVS, dtype=torch.bool)
        side = targets[:, -1, 0, 0]
        if targets[1, -1, 0, 3] > 0.1:
            reachable[1] = side[1] < 0
            trajectory = side[:, None, None].expand(-1, count, ARM_DOF)
        else:
            # The timed approach to the half-turn needs two extra control ticks.
            ticks = 5 if side[1] < 0 else 3
            trajectory = (side[:, None] * torch.linspace(0, 1, ticks))[:, :, None]
            trajectory = trajectory.expand(-1, -1, ARM_DOF)
        return reachable, trajectory

    action._plan_pose_phase = plan_phase
    obj = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    context = _context(scene=_target_scene(obj, timestamp=0, version=0))
    context.robot.qpos[:, ARM_DOF:] = 1  # Both hands start closed and open on approach.
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(internal_axis=torch.tensor([0.0, 0.0, 1.0])),
        geometry={},
        label="axis-object",
        entity_id="target",
    )
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="axis_align",
            goal=AxisAlignGoal(semantics=semantics),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=AxisAlignOptions(
                approach_direction=torch.tensor([0.0, 0.0, 1.0]),
                alignment_offset_m=torch.tensor([0.2, 0, 0]),
            ),
        ),
        context,
    )
    assert plan.plan_success.tolist() == [True, True]
    assert plan.diagnostics.metadata["affordance_sample"]["grasp"]["candidate_ids"] == [
        0,
        1,
    ]
    held = plan.expected_effects.apply(context.task, plan.plan_success).get_held_object(
        "arm"
    )
    assert held is not None
    torch.testing.assert_close(held.object_to_eef, poses)
    positions = _joint_trajectory(plan).positions
    torch.testing.assert_close(positions[:, -1, 0], poses[:, 0, 0])
    approach = plan.segments[0]
    commands = positions[:, approach.start : approach.stop]
    # Row zero finishes opening on its original third tick and holds. The
    # restored row follows its own five-tick arm and hand commands.
    arm = torch.tensor([[0, 0.5, 1, 1, 1], [0, -0.25, -0.5, -0.75, -1]])
    hand = torch.tensor([[1, 0.5, 0, 0, 0], [1, 0.75, 0.5, 0.25, 0]])
    torch.testing.assert_close(
        commands[:, :, :ARM_DOF], arm[:, :, None].expand(-1, -1, ARM_DOF)
    )
    torch.testing.assert_close(
        commands[:, :, ARM_DOF:], hand[:, :, None].expand(-1, -1, HAND_DOF)
    )


def test_axis_align_holds_only_failed_environment_rows() -> None:
    generator = _motion_generator()

    def compute_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor([True, False]), joint_seed + 0.1

    generator.robot.compute_ik.side_effect = compute_ik
    action = _bind_action(generator, AxisAlign())
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(),
        geometry={},
        label="partially-alignable-object",
        entity_id="target",
    )
    context = _context(scene=_target_scene(object_pose, timestamp=0.0, version=0))

    plan = _plan_action(
        action,
        _invocation(
            action,
            AxisAlignGoal(semantics=semantics, grasp_xpos=torch.eye(4)),
            sample_count=20,
        ),
        context,
    )

    trajectory = _joint_trajectory(plan)
    assert plan.plan_success.tolist() == [True, False]
    assert not torch.allclose(trajectory.positions[0], context.robot.qpos[0])
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).expand(trajectory.waypoint_count, -1),
    )


def test_axis_align_validates_goal_and_binding_contract() -> None:
    action = _bind_action(_motion_generator(), AxisAlign())
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(),
        geometry={},
        entity_id="axis-object",
        label="axis-object",
    )

    with pytest.raises(TypeError, match="expects goal AxisAlignGoal"):
        action.resolve_request(
            SkillInvocation(
                skill_id="axis_align",
                goal=object(),
                binding=_binding(action),
            )
        )
    with pytest.raises(ValueError, match="missing=.*grasp"):
        action.resolve_request(
            SkillInvocation(
                skill_id="axis_align",
                goal=AxisAlignGoal(semantics),
                binding=SkillBinding(
                    owner_id=_ACTION_ENGINES[id(action)].binding_owner_id,
                ),
            )
        )


def test_axis_align_handles_opposite_axes_without_nan() -> None:
    action = _bind_action(_motion_generator(), AxisAlign())
    identity = torch.eye(4).repeat(NUM_ENVS, 1, 1)

    eef_keyframes = action._axis_alignment_eef_keyframes(
        identity,
        identity,
        torch.tensor([1.0, 0.0, 0.0]),
        torch.tensor([-1.0, 0.0, 0.0]),
        waypoint_count=3,
    )

    final_axis = torch.matmul(
        eef_keyframes[:, -1, :3, :3], torch.tensor([1.0, 0.0, 0.0])
    )
    assert torch.isfinite(eef_keyframes).all()
    assert torch.allclose(
        final_axis,
        torch.tensor([-1.0, 0.0, 0.0]).expand(NUM_ENVS, -1),
        atol=1.0e-6,
    )


def test_axis_align_turns_a_horizontal_axis_half_way_about_the_vertical() -> None:
    action = _bind_action(_motion_generator(), AxisAlign())
    identity = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    # A diagonal horizontal axis turned to face the opposite way, as a board
    # facing away is turned to face the robot.
    source = torch.tensor([0.6, 0.8, 0.0])

    _, _, axis, angle = action._axis_alignment_parameters(identity, source, -source)

    assert torch.allclose(angle, torch.full((NUM_ENVS,), torch.pi))
    assert torch.allclose(
        axis.abs(), torch.tensor([0.0, 0.0, 1.0]).expand(NUM_ENVS, -1)
    )
    # An upside-down object turned upright keeps the existing fallback.
    _, _, axis, _ = action._axis_alignment_parameters(
        identity, torch.tensor([0.0, 0.0, -1.0]), torch.tensor([0.0, 0.0, 1.0])
    )
    assert torch.allclose(axis, torch.tensor([0.0, -1.0, 0.0]).expand(NUM_ENVS, -1))


def test_axis_align_turns_nearly_opposite_level_axes_about_the_vertical() -> None:
    action = _bind_action(_motion_generator(), AxisAlign())
    identity = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    # A board facing away, tilted a few degrees, is turned to face the robot.
    # The shortest rotation would follow the small tilt and roll it over.
    source = torch.nn.functional.normalize(torch.tensor([-0.07, 1.0, -0.06]), dim=0)
    target = torch.nn.functional.normalize(torch.tensor([0.066, -0.998, 0.0]), dim=0)

    _, _, axis, angle = action._axis_alignment_parameters(identity, source, target)

    rotation = axis_angle_to_rotation_matrix(axis * angle.unsqueeze(1))
    assert torch.allclose(rotation @ source, target.expand(NUM_ENVS, -1), atol=1.0e-5)
    # The object turns around where it stands: its vertical stays up.
    assert (rotation[:, 2, 2] > math.cos(math.radians(5.0))).all()


def test_pick_holds_only_environment_without_a_feasible_grasp() -> None:
    generator = _motion_generator()
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        label="partially-graspable-object",
        entity_id="target",
    )
    action = _bind_action(generator, PickUp())
    action._resolve_grasp_pose = Mock(
        return_value=AffordanceSample(
            success=torch.tensor([True, False]),
            poses=torch.eye(4).repeat(NUM_ENVS, 1, 1),
            metadata={"source": "test"},
        )
    )
    context = _context(
        scene=_target_scene(
            torch.eye(4).repeat(NUM_ENVS, 1, 1),
            timestamp=0.0,
            version=0,
        )
    )

    plan = _plan_action(
        action,
        _invocation(action, GraspGoal(semantics=semantics), sample_count=20),
        context,
    )
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    assert plan.plan_success.tolist() == [True, False]
    trajectory = _joint_trajectory(plan)
    assert not torch.allclose(trajectory.positions[0], context.robot.qpos[0])
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).expand(trajectory.waypoint_count, -1),
    )
    assert all(not frame.active_mask[1].item() for frame in plan.commands.frames)
    held = projected.get_held_object("arm")
    assert held is not None
    assert held.env_mask.tolist() == [True, False]


def test_pick_uses_the_approach_tilt_with_the_most_reachable_grasps() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    angle = math.radians(25.0)
    vertical = torch.tensor([0.0, 0.0, -1.0])
    tilted_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    tilted_pose[:, 0, 3] = 0.5
    # Row 0 keeps more reachable grasps along the configured direction; row 1
    # has two there and nine with the tilt.
    action._resolve_grasp_pose = Mock(
        side_effect=[
            AffordanceSample(
                success=torch.tensor([True, True]),
                poses=torch.eye(4).repeat(NUM_ENVS, 1, 1),
                metadata={"candidate_ids": [3, 4], "valid_candidate_counts": [8, 2]},
            ),
            AffordanceSample(
                success=torch.tensor([True, True]),
                poses=tilted_pose,
                metadata={"candidate_ids": [7, 9], "valid_candidate_counts": [8, 9]},
            ),
        ]
    )
    # Arm base at the origin, object one metre along +x.
    action.robot.get_control_part_base_pose = Mock(
        return_value=torch.eye(4).repeat(NUM_ENVS, 1, 1)
    )
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = 1.0
    checked_directions = []

    def check_selection_along(direction):
        checked_directions.append(direction)
        return Mock()

    sample, directions = action._resolve_grasp_pose_with_tilts(
        ObjectSemantics(
            affordance=AntipodalAffordance(),
            geometry={},
            label="object",
            entity_id="target",
        ),
        object_pose,
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        "gripper",
        PickUpOptions(approach_tilts=(angle,)),
        vertical,
        _context(),
        hand_commands=(torch.zeros(NUM_ENVS, 1), torch.ones(NUM_ENVS, 1)),
        check_selection_along=check_selection_along,
        sample_key="grasp",
    )

    outward = torch.tensor([math.sin(angle), 0.0, -math.cos(angle)])
    retried = action._resolve_grasp_pose.call_args_list[1].args[6]
    torch.testing.assert_close(retried, outward.expand(NUM_ENVS, 3))
    # Each attempt screens its grasps along its own approach direction.
    torch.testing.assert_close(checked_directions[1], retried)
    torch.testing.assert_close(directions, torch.stack([vertical, outward]))
    assert sample.poses[:, 0, 3].tolist() == [0.0, 0.5]
    assert sample.metadata["candidate_ids"] == [3, 9]
    assert sample.metadata["valid_candidate_counts"] == [8, 9]
    assert sample.metadata["approach_tilts"] == pytest.approx([0.0, angle])


def test_pick_tilts_keep_the_alternate_grasp_of_each_row() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import (
        _PairedGraspSample,
    )

    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    angle = math.radians(25.0)
    tilted_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    tilted_pose[:, 0, 3] = 0.5
    other_side = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    other_side[:, 1, 3] = 0.2
    # Row 0 keeps its untilted grasp, which has a tested other side; row 1
    # takes the tilted grasp, which has none.
    action._resolve_grasp_pose = Mock(
        side_effect=[
            _PairedGraspSample(
                success=torch.tensor([True, True]),
                poses=torch.eye(4).repeat(NUM_ENVS, 1, 1),
                metadata={"candidate_ids": [3, 4], "valid_candidate_counts": [8, 2]},
                alternate_ids=torch.tensor([5, 6]),
                alternate_poses=other_side,
            ),
            AffordanceSample(
                success=torch.tensor([True, True]),
                poses=tilted_pose,
                metadata={"candidate_ids": [7, 9], "valid_candidate_counts": [8, 9]},
            ),
        ]
    )
    action.robot.get_control_part_base_pose = Mock(
        return_value=torch.eye(4).repeat(NUM_ENVS, 1, 1)
    )
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = 1.0

    sample, _ = action._resolve_grasp_pose_with_tilts(
        ObjectSemantics(
            affordance=AntipodalAffordance(),
            geometry={},
            label="object",
            entity_id="target",
        ),
        object_pose,
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        "gripper",
        PickUpOptions(approach_tilts=(angle,)),
        torch.tensor([0.0, 0.0, -1.0]),
        _context(),
        hand_commands=(torch.zeros(NUM_ENVS, 1), torch.ones(NUM_ENVS, 1)),
        sample_key="grasp",
    )

    assert isinstance(sample, _PairedGraspSample)
    assert sample.alternate_ids.tolist() == [5, -1]
    torch.testing.assert_close(sample.alternate_poses[0], other_side[0])
    assert sample.poses[:, 0, 3].tolist() == [0.0, 0.5]


def test_pick_checks_the_replanned_tilted_trajectory_on_the_host() -> None:
    """A tilted pickup plans its chosen rows again; the host checks that plan."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    action._resolve_grasp_pose = Mock(
        return_value=AffordanceSample(
            success=torch.tensor([True, True]),
            poses=torch.eye(4).repeat(NUM_ENVS, 1, 1),
            metadata={"valid_candidate_counts": [4, 4]},
        )
    )
    action.robot.get_control_part_base_pose = Mock(
        return_value=torch.eye(4).repeat(NUM_ENVS, 1, 1)
    )
    checked = []

    def check_approach(env_ids, commands):
        checked.append(env_ids.tolist())
        return env_ids != 1

    context = replace(
        _context(
            scene=_target_scene(
                torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0
            )
        ),
        affordance_sampling=AffordanceSamplingContext(
            check_grasp_approach=check_approach
        ),
    )
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        label="object",
        entity_id="target",
    )
    invocation = replace(
        _invocation(action, GraspGoal(semantics=semantics), sample_count=20),
        skill_options=PickUpOptions(approach_tilts=(math.radians(25.0),)),
    )

    plan = _plan_action(action, invocation, context)

    # The mocked selection never calls the check, so this is the final plan.
    assert checked == [[0, 1]]
    assert plan.plan_success.tolist() == [True, False]


def test_pick_normalizes_integer_batch_ik_success_masks() -> None:
    """DexSim integer IK flags become boolean masks before tensor selection."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    poses = torch.eye(4).repeat(NUM_ENVS, 3, 2, 1, 1)
    joint_seed = torch.zeros(NUM_ENVS, ARM_DOF)
    manipulator = JointPositionTarget("arm", tuple(range(ARM_DOF)))

    def compute_batch_ik(
        *,
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert name == "arm"
        return (
            torch.ones(pose.shape[:2], dtype=torch.int32),
            joint_seed.clone(),
        )

    generator.robot.compute_batch_ik.side_effect = compute_batch_ik

    success, qpos = action._compute_batch_candidate_ik(
        poses,
        joint_seed,
        manipulator,
    )

    assert success.dtype is torch.bool
    assert success.shape == (NUM_ENVS, 3, 2)
    assert success.all()
    assert qpos.shape == (NUM_ENVS, 3, 2, ARM_DOF)


def test_pickup_override_cannot_borrow_closed_hand_labels(
    monkeypatch, tmp_path
) -> None:
    from embodichain.lab.sim.atomic_skills.control import (
        JointPositionCommand,
        SkillControlOverrides,
    )
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache
    from embodichain.lab.sim.utility.gripper_geometry import (
        build_gripper_collision_geometry,
    )
    from embodichain.robot_registry import resolve_gripper_defaults
    from embodichain.toolkits.graspkit.pg_grasp import ParallelJawGraspCollisionCfg

    hand = resolve_gripper_defaults("FrankaPandaHand")
    cache = ValidatedGraspCache(
        hand,
        {},
        ParallelJawGraspCollisionCfg(filter_ground_collision=False),
        build_gripper_collision_geometry(hand),
    )
    opened, closed = (
        torch.tensor(
            [hand["joint_commands"][k][n] for n in hand["control_parts"]["eef"]]
        )
        for k in ("open", "grasp")
    )
    action = _bind_action(
        _motion_generator(),
        PickUp(),
        {"hand": ControlPartCommandProfile.joint_positions(open=opened, grasp=closed)},
    )
    _GRASP_GENERATORS[id(action)].validated_labels = cache
    jobs = {}
    calibration = torch.eye(4)
    calibration[2, 3] = 0.012

    from pathlib import Path
    from embodichain.lab.sim.affordance.grasp import cache as cache_module

    def run_worker(argv, *, check):
        work = Path(argv[-1])
        import json

        job = json.loads((work / "job.json").read_text())
        assert job["pose_adjustment"] == {"grasp_frame_to_eef": calibration.tolist()}
        gripper = job["config"]["gripper"]
        retained = gripper["close_qpos"] != gripper["open_qpos"]
        jobs[retained] = gripper
        torch.save(
            {
                "grasp_pose": torch.eye(4).repeat(int(retained), 1, 1),
                "variant_pairs": torch.tensor([[0, -1]])[: int(retained)],
            },
            work / "labels.pt",
        )

    monkeypatch.setattr(cache_module, "_LABEL_CACHE_DIR", tmp_path / "validated")
    monkeypatch.setattr(cache_module, "subprocess", SimpleNamespace(run=run_worker))
    semantics = ObjectSemantics(
        entity_id="target",
        label="target",
        geometry={},
        affordance=AntipodalAffordance(
            mesh_vertices=torch.eye(3) * 0.01, mesh_triangles=torch.tensor([[0, 1, 2]])
        ),
    )
    invocation = replace(
        _invocation(action, GraspGoal(semantics=semantics)),
        skill_options=PickUpOptions(
            grasp_frame_to_eef=calibration,
            # The cached TCP is 40 degrees off this request and needs the override.
            approach_direction=torch.tensor(
                [math.sin(math.radians(40)), 0.0, math.cos(math.radians(40))]
            ),
            approach_alignment_max_angle=math.radians(45),
        ),
        control_overrides=SkillControlOverrides(
            endpoints={
                "primary": {
                    "grasp": {
                        "grasp": JointPositionCommand(torch.stack((closed, opened)))
                    }
                }
            }
        ),
    )
    scene = _target_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0)
    with pytest.raises(FileNotFoundError, match="precompute-grasp-cache"):
        _plan_action(action, invocation, _context(scene=scene))
    assert not jobs and not (tmp_path / "validated").exists()
    from embodichain.lab.sim.atomic_skills import prepare_grasp_request

    engine = _ACTION_ENGINES[id(action)]
    context = _context(scene=scene)
    request = engine.resolve(invocation)
    warmed = prepare_grasp_request(request, engine.grasp_pose_generators, context)
    assert len(warmed["hand"]) == 2
    plan = engine.plan_request(request, context)
    assert {tuple(g["close_qpos"].values()) for g in jobs.values()} == {
        tuple(v.values()) for v in hand["joint_commands"].values()
    }
    assert plan.plan_success.tolist() == [True, False]


def test_validated_pick_checks_the_next_50_without_replacing_a_feasible_row() -> None:
    action = _bind_action(_motion_generator(), PickUp())
    local = torch.eye(4).repeat(101, 1, 1)
    local[:, 0, 3] = torch.arange(len(local))
    objects = torch.eye(4).repeat(2, 1, 1)
    objects[1, 0, 0] = objects[1, 2, 2] = -1
    counts = []

    def feasible(poses, *args):
        counts.append(poses.shape[1])
        return (poses[..., 0, 3] == 50) | (poses[..., 0, 3] <= -99)

    action._grasp_path_feasibility = feasible
    args = (
        "cache",
        objects,
        torch.zeros(2, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(),
        objects[:, :3, 2],
        SimpleNamespace(env_ids=torch.arange(2), affordance_sampling=None),
        "pick",
    )
    order = torch.stack((torch.arange(101), torch.arange(100, -1, -1)))
    sample = action._select_validated_grasp(local, order, *args)
    assert counts == [50, 50]
    assert sample.metadata["candidate_ids"] == [50, 100]
    torch.testing.assert_close(sample.poses, objects @ local[[50, 100]])
    assert sample.metadata["candidate_ranks"] == [50, 0]
    counts.clear()
    limited = (*args[:4], PickUpOptions(max_screened_labels=50), *args[5:])
    bounded = action._select_validated_grasp(local, order, *limited)
    assert counts == [50]
    assert bounded.success.tolist() == [False, True]
    assert bounded.metadata["candidate_ids"] == [-1, 100]
    for limit in (0, True):
        with pytest.raises(ValueError, match="max_screened_labels"):
            PickUpOptions(max_screened_labels=limit)
    empty = action._select_validated_grasp(local[:0], order[:, :0], *args)
    assert empty.success.tolist() == [False, False]
    assert empty.metadata["candidate_ids"] == [-1, -1]


def test_validated_labels_preserve_affordance_branches_and_preferred_pose():
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp
    from embodichain.lab.sim.atomic_skills.affordance_sampling import (
        AffordanceSamplingContext,
    )

    local = torch.eye(4).repeat(5, 1, 1)
    local[:, 0, 3] = torch.tensor([-1.0, 0.0, 0.02, 0.02, 0.04])
    objects = torch.eye(4).repeat(3, 1, 1)
    objects[:, 1, 3] = torch.tensor([0.0, 1.0, 2.0])
    order = torch.arange(5).expand(3, -1)
    sample = select_ranked_grasp(
        (local, order, "physical"),
        objects,
        torch.arange(3),
        "pick",
        lambda world: world[..., 0, 3] >= 0,
        sampling=AffordanceSamplingContext(
            count=4,
            branch_overrides=(0, 1, 3),
            preferred_local_poses=(("pick", tuple(local[2].flatten().tolist())),),
        ),
    )
    assert sample.metadata["candidate_ids"] == [1, 2, 1]
    assert sample.metadata["unique_candidate_counts"] == [3, 3, 3]
    assert sample.metadata["reused"] == [False, False, True]
    assert sample.metadata["matched_preferred_local_pose"] == [False, True, False]
    torch.testing.assert_close(sample.poses, objects @ local[[1, 2, 1]])


def test_reachable_path_rejects_arm_configurations_in_the_planning_world() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import reachable_path

    # IK always succeeds; each candidate's joints carry its pose's x.
    robot = SimpleNamespace(
        compute_batch_ik=lambda *, pose, name, joint_seed, **_: (
            torch.ones(pose.shape[:2], dtype=torch.bool),
            pose[..., 0, 3, None].expand(*pose.shape[:2], 2),
        )
    )
    poses = torch.eye(4).repeat(1, 3, 1, 1)
    poses[0, :, 0, 3] = torch.tensor([0.1, 0.6, 0.2])
    checked = []

    def validate_joint_trajectory(trajectory, *, control_part):
        checked.append(control_part)
        # The planning world rejects joints beyond 0.5, as a table would.
        return trajectory[..., 0] < 0.5

    planner = SimpleNamespace(
        supports_joint_trajectory_validation=True,
        dynamic_collision_entity_ids=(),
        validate_joint_trajectory=validate_joint_trajectory,
    )
    args = (robot, "arm", torch.zeros(1, 2), None, (poses,))

    assert reachable_path(*args).tolist() == [[True, True, True]]
    screened = reachable_path(*args, collision_checker=planner)
    assert screened.tolist() == [[True, False, True]]
    assert checked == ["arm"]
    # Without a validating static world the screen stays off.
    live = SimpleNamespace(
        **{**vars(planner), "dynamic_collision_entity_ids": ("cup",)}
    )
    assert reachable_path(*args, collision_checker=live).tolist() == [[True] * 3]


def test_validated_grasp_checks_commanded_approach_before_selection() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp

    poses = torch.eye(4).repeat(3, 1, 1)
    poses[:, 0, 3] = torch.tensor([0.0, 0.03, 0.05])

    # All labels pass IK. The nominal approach is obstructed on row zero;
    # row one accepts it and row two has no clear approach.
    def clear(selected, active):
        return torch.stack((selected[0, 0, 3] > 0, active[1], ~active[2]))

    selected = select_ranked_grasp(
        (poses, torch.arange(3).expand(3, -1), "physical"),
        torch.eye(4).expand(3, -1, -1),
        torch.arange(3),
        "pick",
        lambda p: torch.ones(p.shape[:2], dtype=torch.bool),
        check_selection=clear,
    )
    assert selected.success.tolist() == [True, True, False]
    assert selected.metadata["candidate_ids"] == [1, 0, -1]


def test_validated_grasp_pairs_use_reachable_sides_and_retry_the_same_group() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp

    labels = torch.eye(4).repeat(4, 1, 1)
    labels[1::2, :3, :2] *= -1
    labels[2:, 0, 3] = 0.1
    # Two viable sides, one physically certified side, and an empty row.
    groups = torch.tensor(
        [
            [[0, 1], [2, 3]],
            [[0, 1], [2, 3]],
            [[-1, 1], [2, 3]],
            [[0, 1], [2, 3]],
            [[-1, -1], [-1, -1]],
            [[0, 1], [2, 3]],
        ]
    )
    objects = torch.eye(4).repeat(len(groups), 1, 1)
    ref = objects.clone()
    ref[:2, :3, :2] *= -1

    def reachable(world: torch.Tensor) -> torch.Tensor:
        ok = torch.ones(world.shape[:2], dtype=torch.bool)
        # Row 1 cannot reach the closer, mirrored label.
        ok[1] = world[1, :, 0, 0] > 0
        return ok

    checked = []

    def clear(world: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        checked.append(world.clone())
        ok = active.clone()
        # An obstacle blocks row 3's original, including on the nominal group.
        ok[3] = world[3, 0, 0] < 0
        # Both sides of row 5's first group collide.
        ok[5] = world[5, 0, 3] > 0
        return ok

    selected = select_ranked_grasp(
        (labels, groups, "physical"),
        objects,
        torch.arange(len(groups)),
        "pick",
        reachable,
        check_selection=clear,
        reference_pose=lambda: ref,
    )
    # Row 2 has only the far side at rank zero and a reachable near side at rank one.
    assert selected.metadata["candidate_ids"] == [1, 0, 2, 1, -1, 2]
    assert selected.metadata["candidate_ranks"] == [0, 0, 1, 0, -1, 1]
    assert selected.metadata["candidate_sides"] == [1, 0, 0, 1, -1, 0]
    assert selected.metadata["valid_candidate_counts"] == [2, 2, 2, 2, 0, 1]
    assert selected.success.tolist() == [True, True, True, True, False, True]
    # While row 5 changes groups, row 3 must keep the surviving mirrored side.
    assert sum(bool(world[3, 0, 0] > 0) for world in checked) == 1
    torch.testing.assert_close(checked[-1], selected.poses)
    torch.testing.assert_close(
        torch.tensor(selected.metadata["selected_poses"]), selected.poses
    )


def test_validated_grasp_least_motion_keeps_cache_order_within_tolerance() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp

    poses = torch.eye(4).repeat(4, 1, 1)
    poses[:, 0, 3] = torch.tensor([0.0, 0.01, 0.02, 0.03])
    args = (
        (poses, torch.arange(4).expand(2, -1), "physical"),
        torch.eye(4).expand(2, -1, -1),
        torch.arange(2),
        "pick",
        lambda p: (p[..., 0, 3] - 0.02).abs() > 1e-6,  # label 2 is unreachable
    )

    # Row zero travels 3 rad to label 0, 1 rad to label 1 and 0.5 rad to label
    # 3; every label costs row one the same, so cache order decides there.
    def motion(p: torch.Tensor) -> torch.Tensor:
        x = p[..., 0, 3]
        cost = torch.ones_like(x)
        cost[0] = torch.where(x[0] < 0.005, 3.0, torch.where(x[0] > 0.025, 0.5, 1.0))
        return cost

    assert select_ranked_grasp(*args).metadata["candidate_ids"] == [0, 0]
    counted = select_ranked_grasp(*args, count_reachable=True)
    assert counted.metadata["reachable_group_counts"] == [3, 3]
    assert counted.metadata["candidate_ids"] == [0, 0]
    least = select_ranked_grasp(*args, motion_cost=motion)
    assert least.metadata["candidate_ids"] == [3, 0]
    # Within the tolerance of the least travel the cache order decides, so row
    # zero keeps label 1 and only label 0, two radians more, ranks later.
    tolerant = select_ranked_grasp(*args, motion_cost=motion, motion_tolerance=1.0)
    assert tolerant.metadata["candidate_ids"] == [1, 0]


@pytest.mark.parametrize("through_transport", [False, True])
def test_pick_least_motion_can_count_the_swing_of_the_transport(
    through_transport: bool,
) -> None:
    action = _bind_action(_motion_generator(), PickUp())

    def solve(poses, seed, manipulator):
        # Joint 0 follows the TCP height; joint 1 swings 3 rad when the second
        # candidate (x = 0.1) is held at the raised downstream target.
        qpos = torch.zeros(*poses.shape[:3], ARM_DOF)
        qpos[..., 0] = poses[..., 2, 3]
        qpos[..., 1] = torch.where(poses[..., 2, 3] > 0.5, 30.0 * poses[..., 0, 3], 0.0)
        return torch.ones(poses.shape[:3], dtype=torch.bool), qpos

    action._compute_batch_candidate_ik = solve
    grasps = torch.eye(4).repeat(NUM_ENVS, 2, 1, 1, 1)
    grasps[:, 1, :, 0, 3] = 0.1
    target = torch.eye(4)
    target[2, 3] = 1.0
    options = PickUpOptions(
        downstream_object_target_poses=(target,),
        least_motion_through_transport=through_transport,
    )
    _, travel = action._grasp_path_feasibility(
        grasps,
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        options,
        None,
        return_travel=True,
    )
    # Up to the pre-grasp and down to the grasp; through the transport also up
    # through the lift to the target 1 m high, plus the 3 rad swing.
    approach = 2 * options.pre_grasp_distance
    expected = [approach + 1.0, approach + 4.0] if through_transport else [approach] * 2
    torch.testing.assert_close(travel[..., 0], torch.tensor([expected] * NUM_ENVS))


def test_validated_grasp_pairs_rank_groups_and_break_rotation_ties() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp

    # 32 reachable groups use 64 TCPs, more than one bounded IK call.
    group_count = 32
    labels = torch.eye(4).repeat(2 * group_count, 1, 1)
    labels[1::2, :3, :2] *= -1
    labels[:, 0, 3] = torch.arange(group_count).repeat_interleave(2)
    groups = torch.arange(len(labels)).reshape(1, group_count, 2)
    objects = torch.eye(4)[None]
    # Both horizontal jaw rolls are a half-turn away from this upside-down TCP.
    ref = objects.clone()
    ref[:, :3, 1:3] *= -1

    scored = []

    def travel(world: torch.Tensor) -> torch.Tensor:
        scored.append(world.shape[1])
        # The mirrored side and grasps with larger x need less joint travel.
        assert world.shape[1] <= 50
        return group_count - world[..., 0, 3] + world[..., 0, 0]

    def reachable(world: torch.Tensor) -> torch.Tensor:
        return torch.ones(world.shape[:2], dtype=torch.bool)

    args = (labels, groups, "physical"), objects, torch.tensor([0]), "pick"
    tied = select_ranked_grasp(
        *args,
        reachable,
        reference_pose=lambda: ref,
        tie_break_cost=travel,
        check_selection=lambda poses, active: active,
    )
    assert tied.metadata["candidate_ids"] == [1]
    assert sum(scored) == 2 * group_count
    scored.clear()
    closer = select_ranked_grasp(
        *args, reachable, reference_pose=lambda: objects, tie_break_cost=travel
    )
    assert closer.metadata["candidate_ids"] == [0]
    bounded = select_ranked_grasp(
        *args,
        reachable,
        motion_cost=travel,
        motion_candidates=2,
        check_selection=lambda poses, active: active,
    )
    assert sum(scored) == 4  # Only the two groups in the motion shortlist.
    assert bounded.metadata["candidate_ids"] == [3]
    assert bounded.metadata["candidate_ranks"] == [1]


def test_validated_grasp_replays_a_preferred_side_across_different_wrists() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp
    from embodichain.lab.sim.atomic_skills.affordance_sampling import (
        AffordanceSamplingContext,
    )

    poses = torch.eye(4).repeat(6, 1, 1)
    poses[1::2, :3, :2] *= -1
    poses[:, 0, 3] = torch.tensor([0, 0, 0.02, 0.02, 0.09, 0.09])
    order = torch.arange(6).reshape(1, 3, 2).expand(4, -1, -1)
    objects = torch.eye(4).repeat(4, 1, 1)
    objects[1, :3, :2] *= -1
    objects[:, 1, 3] = torch.arange(4)
    wrists = objects.clone()
    wrists[1, :3, :2] *= -1

    def clear(world: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        # The preferred pose is blocked only on the last row. Keep its group.
        ok = active.clone()
        ok[-1] = world[-1, 0, 0] > 0
        return ok

    sample = select_ranked_grasp(
        (poses, order, "physical"),
        objects,
        torch.arange(4),
        "pick",
        lambda world: torch.ones(world.shape[:2], dtype=torch.bool),
        reference_pose=lambda: wrists,
        check_selection=clear,
        sampling=AffordanceSamplingContext(
            count=3,
            branch_overrides=(1, 1, 0, 1),
            preferred_local_poses=(("pick", tuple(poses[3].flatten().tolist())),),
        ),
    )
    assert sample.metadata["candidate_ids"] == [3, 3, 0, 2]
    assert sample.metadata["matched_preferred_local_pose"] == [True, True, False, False]
    torch.testing.assert_close(sample.poses, objects @ poses[[3, 3, 0, 2]])


def test_validated_singleton_groups_screen_only_the_present_side() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp

    count = 101
    poses = torch.eye(4).repeat(count, 1, 1)
    poses[:, 0, 3] = torch.arange(count)
    order = torch.full((2, count, 2), -1)
    order[0, :, 0] = order[1, :, 1] = torch.arange(count)
    screened = []

    def reachable(world: torch.Tensor) -> torch.Tensor:
        screened.append(world.shape[1])
        return world[..., 0, 3] >= 99

    sample = select_ranked_grasp(
        (poses, order, "physical"),
        torch.eye(4).expand(2, -1, -1),
        torch.arange(2),
        "pick",
        reachable,
    )
    assert sum(screened) == 100
    assert sample.metadata["candidate_sides"] == [0, 1]
    assert sample.metadata["candidate_ids"] == [99, 99]


@pytest.mark.parametrize("tilts", [(), (0.3,)], ids=["vertical", "tilted"])
def test_pick_gives_a_grasp_the_planner_rejects_way_to_the_next_label(
    monkeypatch: pytest.MonkeyPatch, tilts: tuple[float, ...]
) -> None:
    """Without an approach check, the planner itself checks the selected grasp."""
    from embodichain.lab.sim.atomic_skills.primitives import pick_up as pick_up_module

    action = _bind_action(_motion_generator(), PickUp())
    local = torch.eye(4).repeat(3, 1, 1)
    local[:, 1:3, 1:3] *= -1  # downward-facing label TCPs
    local[:, 0, 3] = torch.tensor([0.0, 0.01, 0.02])
    order = torch.arange(3).expand(NUM_ENVS, -1)
    monkeypatch.setattr(
        pick_up_module,
        "validated_label_provider",
        lambda generator, hand, **_: lambda *args, **kwargs: (local, order, "labels"),
    )
    # Every label passes the kinematic screen.
    action._grasp_path_feasibility = lambda poses, *args, **kwargs: torch.ones(
        poses.shape[:3], dtype=torch.bool
    )
    planned = []
    plan_pickup = action._get_full_pickup_trajectory

    def collision_aware_pickup(grasp_xpos, *args, **kwargs):
        success, full, lengths = plan_pickup(grasp_xpos, *args, **kwargs)
        planned.append(grasp_xpos[:, 0, 3].tolist())
        # As a collision world would, the planner rejects the best label.
        return success & (grasp_xpos[:, 0, 3] > 0.005), full, lengths

    action._get_full_pickup_trajectory = collision_aware_pickup
    semantics = ObjectSemantics(
        entity_id="target",
        label="target",
        geometry={},
        affordance=AntipodalAffordance(
            mesh_vertices=torch.eye(3) * 0.01, mesh_triangles=torch.tensor([[0, 1, 2]])
        ),
    )
    scene = _target_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0)

    invocation = replace(
        _invocation(action, GraspGoal(semantics=semantics)),
        skill_options=PickUpOptions(approach_tilts=tilts),
    )
    # The arm base stands one metre from the object, so a tilt is possible.
    base = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    base[:, 0, 3] = -1.0
    action.robot.get_control_part_base_pose = Mock(return_value=base)

    plan = _plan_action(action, invocation, _context(scene=scene))

    assert plan.plan_success.tolist() == [True] * NUM_ENVS
    # The selection planned the best label, then the next. The configured
    # direction keeps its grasp, so no tilt is tried; a tilted pick plans the
    # chosen label once more, as after any tilt search.
    next_label = pytest.approx([0.01] * NUM_ENVS)
    assert planned == [[0.0] * NUM_ENVS, next_label] + [next_label] * bool(tilts)


@pytest.mark.parametrize("left_out_label", [0.0, 0.01], ids=["rejected", "chosen"])
@pytest.mark.parametrize("tilts", [(), (0.3,)], ids=["vertical", "tilted"])
def test_pick_notes_only_what_the_plan_of_its_chosen_grasp_left_out(
    monkeypatch: pytest.MonkeyPatch, tilts: tuple[float, ...], left_out_label: float
) -> None:
    """A grasp the host check rejects takes the obstacles its plan left out along."""
    from embodichain.lab.sim.atomic_skills.primitives import pick_up as pick_up_module
    from embodichain.lab.sim.motion._left_out_obstacles import (
        _note_left_out_obstacles,
    )

    action = _bind_action(_motion_generator(), PickUp())
    local = torch.eye(4).repeat(3, 1, 1)
    local[:, 1:3, 1:3] *= -1  # downward-facing label TCPs
    local[:, 0, 3] = torch.tensor([0.0, 0.01, 0.02])
    order = torch.arange(3).expand(NUM_ENVS, -1)
    monkeypatch.setattr(
        pick_up_module,
        "validated_label_provider",
        lambda generator, hand, **_: lambda *args, **kwargs: (local, order, "labels"),
    )
    action._grasp_path_feasibility = lambda poses, *args, **kwargs: torch.ones(
        poses.shape[:3], dtype=torch.bool
    )
    planned = []
    plan_pickup = action._get_full_pickup_trajectory

    def pickup_planned_without_pot(grasp_xpos, *args, **kwargs):
        planned.append(grasp_xpos[:, 0, 3].clone())
        if torch.allclose(grasp_xpos[:, 0, 3], torch.tensor(left_out_label)):
            # What cuRobo notes when it plans this grasp again without the pot.
            _note_left_out_obstacles(("pot",))
        return plan_pickup(grasp_xpos, *args, **kwargs)

    action._get_full_pickup_trajectory = pickup_planned_without_pot

    def check_approach(env_ids, approach):
        # The host world keeps the pot, and it blocks the best label's approach.
        return planned[-1][env_ids] > 0.005

    semantics = ObjectSemantics(
        entity_id="target",
        label="target",
        geometry={},
        affordance=AntipodalAffordance(
            mesh_vertices=torch.eye(3) * 0.01, mesh_triangles=torch.tensor([[0, 1, 2]])
        ),
    )
    scene = _target_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0)
    invocation = replace(
        _invocation(action, GraspGoal(semantics=semantics)),
        skill_options=PickUpOptions(approach_tilts=tilts),
    )
    base = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    base[:, 0, 3] = -1.0
    action.robot.get_control_part_base_pose = Mock(return_value=base)
    context = replace(
        _context(scene=scene),
        affordance_sampling=AffordanceSamplingContext(
            check_grasp_approach=check_approach
        ),
    )

    plan = _plan_action(action, invocation, context)

    assert plan.plan_success.tolist() == [True] * NUM_ENVS
    assert planned[0].tolist() == [0.0] * NUM_ENVS
    assert planned[-1].tolist() == pytest.approx([0.01] * NUM_ENVS)
    # The plan executes the next label, so the pot's motion still counts for
    # it unless that label's own plan was computed without the pot.
    assert ("pot" in plan.collision_ignored_entities) is (left_out_label == 0.01)


@pytest.mark.parametrize("along_axis", [False, True])
def test_pick_along_label_axes_prefers_labels_validated_on_the_resting_face(
    monkeypatch: pytest.MonkeyPatch, along_axis: bool
) -> None:
    from embodichain.lab.sim.atomic_skills.primitives import pick_up as pick_up_module

    action = _bind_action(_motion_generator(), PickUp())
    requests = []

    def labels(*args, **kwargs):
        requests.append(kwargs)
        return torch.eye(4)[None], torch.zeros(NUM_ENVS, 1, dtype=torch.long), "l"

    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    cache = object.__new__(ValidatedGraspCache)
    object.__setattr__(cache, "_rank", labels)
    monkeypatch.setattr(
        pick_up_module, "validated_label_provider", lambda generator, hand, **_: cache
    )
    semantics = ObjectSemantics(
        entity_id="target",
        label="target",
        geometry={},
        affordance=AntipodalAffordance(
            mesh_vertices=torch.eye(3) * 0.01, mesh_triangles=torch.tensor([[0, 1, 2]])
        ),
    )
    scene = _target_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0)
    invocation = replace(
        _invocation(action, GraspGoal(semantics=semantics)),
        skill_options=PickUpOptions(
            approach_along_grasp_axis=along_axis,
            release_clearance=0.005 if along_axis else None,
        ),
    )
    _plan_action(action, invocation, _context(scene=scene))
    assert requests
    assert all(
        request.get("prefer_validated_rest", False) is along_axis
        and request.get("release_clearance") == (0.005 if along_axis else None)
        for request in requests
    )


def test_near_roll_search_keeps_far_fallback_across_ik_blocks() -> None:
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp

    count = 52
    labels = torch.eye(4).repeat(count, 1, 1)
    labels[:50, :3, :2] *= -1
    labels[:, 0, 3] = torch.arange(count)
    # Each group has just one physically certified side. In the second row
    # neither near side passes IK; in the first row only the final one does.
    order = torch.full((2, count, 2), -1)
    order[:, :, 1] = torch.arange(count)
    objects = torch.eye(4).repeat(2, 1, 1)
    objects[0, :3, :2] *= -1
    # Distinct command groups own separate blocks in the concatenated pool.
    labels = torch.cat((labels, labels.clone()))
    order[1, :, 1] += count

    def reachable(world: torch.Tensor) -> torch.Tensor:
        x = world[..., 0, 3].abs()
        return torch.stack((x[0] != 50, x[1] < 50))

    result = select_ranked_grasp(
        (labels, order, "paired"),
        objects,
        torch.arange(2),
        "grasp",
        reachable,
        reference_pose=lambda: objects,
    )
    assert result.metadata["candidate_ids"] == [51, count]
    assert result.metadata["candidate_ranks"] == [51, 0]
    assert result.metadata["candidate_sides"] == [1, 1]


def test_pick_maps_canonical_grasp_frames_to_the_robot_eef() -> None:
    """Endpoint calibration is applied after canonical grasp generation."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    grasp_xpos = torch.eye(4).repeat(NUM_ENVS, 1, 1, 1)
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    start_qpos = torch.zeros(NUM_ENVS, ARM_DOF)
    manipulator = JointPositionTarget("arm", tuple(range(ARM_DOF)))
    grasp_frame_to_eef = torch.tensor(
        (
            (0.0, 1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )

    def feasible_ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del joint_seed, manipulator
        return (
            torch.ones(poses.shape[:3], dtype=torch.bool),
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = Mock(side_effect=feasible_ik)

    selected, success, *_ = action._select_feasible_grasp_variants(
        grasp_xpos,
        start_qpos,
        object_pose,
        manipulator,
        PickUpOptions(grasp_frame_to_eef=grasp_frame_to_eef),
        torch.tensor((0.0, 0.0, 1.0)),
    )

    assert success.all()
    assert torch.allclose(
        selected,
        grasp_frame_to_eef.expand(NUM_ENVS, 1, -1, -1),
    )


def test_validated_grasp_motion_cost_ranks_the_reachable_labels() -> None:
    """A motion cost reorders the collected reachable labels; none keeps cache order."""
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp

    local = torch.eye(4).repeat(4, 1, 1)
    local[:, 0, 3] = torch.tensor([0.0, 0.1, 0.2, 0.3])
    objects = torch.eye(4).repeat(2, 1, 1)
    order = torch.arange(4).expand(2, -1)

    def reachable(world: torch.Tensor) -> torch.Tensor:
        return torch.ones(world.shape[:2], dtype=torch.bool)

    def travel(world: torch.Tensor) -> torch.Tensor:
        # Label 2 needs the least joint motion; label 0 the most.
        return (world[..., 0, 3] - 0.2).abs()

    first = select_ranked_grasp(
        (local, order, "physical"), objects, torch.arange(2), "pick", reachable
    )
    nearest = select_ranked_grasp(
        (local, order, "physical"),
        objects,
        torch.arange(2),
        "pick",
        reachable,
        motion_cost=travel,
    )
    # A collision check keeps a larger pool, but only the first two reachable
    # labels are compared by motion; label 2, the nearest overall, is not.
    limited = select_ranked_grasp(
        (local, order, "physical"),
        objects,
        torch.arange(2),
        "pick",
        reachable,
        check_selection=lambda poses, active: active,
        motion_cost=travel,
        motion_candidates=2,
    )
    # Equal travel keeps the cache rank; a small but distinct travel still decides.
    equal_travel = select_ranked_grasp(
        (local, order, "physical"),
        objects,
        torch.arange(2),
        "pick",
        reachable,
        motion_cost=lambda world: torch.zeros(world.shape[:2]),
    )
    small_difference = select_ranked_grasp(
        (local, order, "physical"),
        objects,
        torch.arange(2),
        "pick",
        reachable,
        motion_cost=lambda world: -world[..., 0, 3] * 1.0e-7,
    )
    # Large joint weights cannot move a compared label behind the uncompared ones.
    heavy = select_ranked_grasp(
        (local, order, "physical"),
        objects,
        torch.arange(2),
        "pick",
        reachable,
        check_selection=lambda poses, active: active,
        motion_cost=lambda world: travel(world) * 1.0e8,
        motion_candidates=1,
    )
    assert equal_travel.metadata["candidate_ids"] == [0, 0]
    assert small_difference.metadata["candidate_ids"] == [3, 3]
    assert heavy.metadata["candidate_ids"] == [0, 0]
    assert first.metadata["candidate_ids"] == [0, 0]
    assert nearest.metadata["candidate_ids"] == [2, 2]
    assert limited.metadata["candidate_ids"] == [1, 1]


def test_validated_grasp_ranking_reuses_the_screened_travel() -> None:
    """Travel returned by the reachability screen ranks labels without new IK."""
    from embodichain.lab.sim.atomic_skills._grasp_selection import select_ranked_grasp

    local = torch.eye(4).repeat(4, 1, 1)
    local[:, 0, 3] = torch.tensor([0.0, 0.1, 0.2, 0.3])
    objects = torch.eye(4).repeat(2, 1, 1)
    order = torch.arange(4).expand(2, -1)

    def screened(world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        reachable = world[..., 0, 3] < 0.25  # label 3 is unreachable
        return reachable, (world[..., 0, 3] - 0.2).abs()

    def not_called(world: torch.Tensor) -> torch.Tensor:
        raise AssertionError("the screened travel should be reused")

    sample = select_ranked_grasp(
        (local, order, "physical"),
        objects,
        torch.arange(2),
        "pick",
        screened,
        motion_cost=not_called,
        tie_break_cost=not_called,
    )

    assert sample.metadata["candidate_ids"] == [2, 2]


@pytest.mark.parametrize("least_motion", (False, True))
def test_pick_least_motion_chooses_roll_variant_by_joint_travel(
    least_motion: bool,
) -> None:
    """From a start both roll variants match equally, joint travel decides the side."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    grasp_xpos = torch.eye(4).repeat(NUM_ENVS, 1, 1, 1)
    mirrored = grasp_xpos.clone()
    mirrored[..., :3, 0] *= -1
    mirrored[..., :3, 1] *= -1
    # The current TCP matches the original roll, so the rotation error prefers it.
    generator.robot.compute_fk.side_effect = None
    generator.robot.compute_fk.return_value = grasp_xpos[:, 0]

    def ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del joint_seed, manipulator
        qpos = torch.zeros(*poses.shape[:3], ARM_DOF)
        qpos[..., 0, ARM_DOF - 1] = 3.0  # the original roll needs the wrist turned
        return torch.ones(poses.shape[:3], dtype=torch.bool), qpos

    action._compute_batch_candidate_ik = Mock(side_effect=ik)
    selected, success, *_ = action._select_feasible_grasp_variants(
        grasp_xpos,
        torch.zeros(NUM_ENVS, ARM_DOF),
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(prefer_least_joint_motion=least_motion),
        torch.tensor((0.0, 0.0, 1.0)),
    )

    assert success.all()
    assert torch.allclose(selected, mirrored if least_motion else grasp_xpos)


@pytest.mark.parametrize("twin_feasible", (True, False))
def test_pick_least_motion_takes_the_fixed_grasp_half_turn_twin(
    twin_feasible: bool,
) -> None:
    """A fixed grasp is replaced by its half-turn twin only when the twin is reachable and nearer."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    grasp_xpos = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    mirrored = grasp_xpos.clone()
    mirrored[..., :3, 0] *= -1
    mirrored[..., :3, 1] *= -1

    def ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del joint_seed, manipulator
        qpos = torch.zeros(*poses.shape[:3], ARM_DOF)
        qpos[..., 0, ARM_DOF - 1] = 3.0
        success = torch.ones(poses.shape[:3], dtype=torch.bool)
        success[..., 1] = twin_feasible
        return success, qpos

    action._compute_batch_candidate_ik = Mock(side_effect=ik)
    selected = action._least_motion_fixed_grasp(
        grasp_xpos,
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(prefer_least_joint_motion=True),
    )

    assert torch.allclose(selected, mirrored if twin_feasible else grasp_xpos)


def test_pick_least_motion_falls_back_to_the_authored_grasp() -> None:
    """Where the half-turn twin's trajectory fails, the authored grasp is planned."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    authored = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    twin = authored.clone()
    twin[:, :3, 0] = -twin[:, :3, 0]
    twin[:, :3, 1] = -twin[:, :3, 1]
    selected = twin.clone()
    selected[0] = authored[0]  # env 0 kept the authored grasp
    lengths = {"approach": 2, "close": 1, "lift": 1}
    planned_twin = (
        torch.tensor([True] + [False] * (NUM_ENVS - 1)),
        torch.zeros(NUM_ENVS, 4, ARM_DOF),
        lengths,
    )
    planned = []

    def plan(poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        planned.append(poses)
        return (
            torch.ones(NUM_ENVS, dtype=torch.bool),
            torch.ones(NUM_ENVS, 4, ARM_DOF),
            dict(lengths),
        )

    grasp, success, full, merged = action._fall_back_to_authored_grasp(
        authored, selected, planned_twin, plan
    )

    assert len(planned) == 1 and torch.equal(planned[0], authored)
    assert success.all()
    assert torch.equal(grasp, authored)
    assert merged == lengths
    assert torch.equal(full[0], torch.zeros(4, ARM_DOF))  # env 0 keeps its plan
    assert torch.equal(full[1:], torch.ones(NUM_ENVS - 1, 4, ARM_DOF))


def test_pick_least_motion_keeps_unscored_reachable_grasps() -> None:
    """Grasps beyond the compared shortlist stay reachable, after it, in cost order."""
    costs = torch.tensor([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])
    valid = torch.tensor([[True, True, True], [True, False, True]])
    # Grasp 1 travels least, but only the first reachable grasp is compared.
    travel = torch.tensor([[2.0, 0.5, 0.1], [2.0, 0.5, 0.1]])
    ranked = PickUp._least_motion_costs(costs, valid, travel, limit=1)

    assert torch.isfinite(ranked[valid]).all()
    assert ranked[0].argsort().tolist() == [0, 1, 2]
    assert ranked[1, 1] == costs[1, 1]  # unreachable keeps its cost
    assert ranked[1, 0] < ranked[1, 2]
    # With every grasp compared, travel decides.
    assert PickUp._least_motion_costs(costs, valid, travel, limit=3)[
        0
    ].argsort().tolist() == [2, 1, 0]
    # The order does not depend on the travel's scale (large joint weights).
    assert PickUp._least_motion_costs(costs, valid, travel * 1.0e8, limit=1)[
        0
    ].argsort().tolist() == [0, 1, 2]
    # A compared grasp whose travel is not finite goes last among the compared.
    unmeasured = torch.tensor([[torch.inf, 0.5, 0.1], [torch.nan, 0.5, 0.1]])
    assert PickUp._least_motion_costs(costs, valid, unmeasured, limit=3)[
        0
    ].argsort().tolist() == [2, 1, 0]
    assert torch.equal(
        PickUp._least_motion_costs(costs, valid, unmeasured, limit=3)[1],
        torch.tensor([1.0, 0.2, 0.0]),
    )


@pytest.mark.parametrize("lift", (0.0, 0.1))
def test_pick_least_motion_travel_starts_after_the_initial_lift(lift: float) -> None:
    """With an initial lift, joint travel is measured from the clearance waypoint."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    generator.robot.compute_fk.side_effect = None
    generator.robot.compute_fk.return_value = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    seeds: list[torch.Tensor] = []

    def ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del manipulator
        qpos = torch.zeros(*poses.shape[:3], ARM_DOF)
        if poses.shape[1:3] == (1, 1) and torch.allclose(
            poses[..., 2, 3], torch.tensor(lift)
        ):
            qpos[..., 0] = 1.0  # the clearance waypoint
        else:
            seeds.append(joint_seed)
            qpos[:, 0, :, 0] = 0.1  # candidate 0
            qpos[:, 1, :, 0] = 0.9  # candidate 1
        return torch.ones(poses.shape[:3], dtype=torch.bool), qpos

    action._compute_batch_candidate_ik = Mock(side_effect=ik)
    grasps = torch.eye(4).repeat(NUM_ENVS, 2, 1, 1)
    grasps[..., 2, 3] = 0.5
    travel = action._joint_motion_cost(
        grasps,
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(prefer_least_joint_motion=True, initial_lift_height=lift),
    )

    if lift:
        assert torch.allclose(seeds[0][:, 0], torch.ones(NUM_ENVS))
        assert torch.allclose(travel, torch.tensor([[1.9, 1.1]] * NUM_ENVS))
    else:
        assert torch.allclose(travel, torch.tensor([[0.1, 0.9]] * NUM_ENVS))


def test_pick_least_motion_fixed_grasp_uses_the_grasp_axis_approach() -> None:
    """Twin comparison and execution share the sideways TCP approach."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    # A sideways grasp: TCP +Z along world +X.
    grasp_xpos = torch.tensor(
        (
            (0.0, 0.0, 1.0, 0.5),
            (0.0, 1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0, 0.2),
            (0.0, 0.0, 0.0, 1.0),
        )
    ).repeat(NUM_ENVS, 1, 1)
    seen: list[torch.Tensor] = []

    def ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del joint_seed, manipulator
        seen.append(poses.clone())
        return (
            torch.ones(poses.shape[:3], dtype=torch.bool),
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = Mock(side_effect=ik)
    options = PickUpOptions(
        prefer_least_joint_motion=True,
        fixed_object_to_eef=torch.eye(4),
        pre_grasp_distance=0.1,
    )
    action._least_motion_fixed_grasp(
        grasp_xpos,
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        options,
    )

    pre_grasp = seen[0]
    torch.testing.assert_close(
        pre_grasp[..., :3, 3],
        torch.tensor((0.4, 0.0, 0.2)).expand_as(pre_grasp[..., :3, 3]),
    )


@pytest.mark.parametrize("variant", (None, "closest"))
@pytest.mark.parametrize(
    "feasible_variants", ((True, True), (True, False), (False, True), (False, False))
)
def test_pick_default_grasp_variant_preserves_closest_feasible_selection(
    variant: str | None, feasible_variants: tuple[bool, bool]
) -> None:
    """Default pickup keeps the nearest feasible roll independently per row."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    grasp_xpos = torch.eye(4).repeat(NUM_ENVS, 1, 1, 1)
    mirrored = grasp_xpos.clone()
    mirrored[..., :3, 0] *= -1
    mirrored[..., :3, 1] *= -1
    # Each row starts at a different symmetric roll, making the nearest side
    # unambiguous when both variants pass screening.
    start_poses = torch.cat((grasp_xpos[:1, 0], mirrored[1:, 0]))
    generator.robot.compute_fk.side_effect = None
    generator.robot.compute_fk.return_value = start_poses

    def feasible_ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del joint_seed, manipulator
        return (
            torch.tensor(feasible_variants).expand(poses.shape[:3]).clone(),
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = Mock(side_effect=feasible_ik)
    options = (
        PickUpOptions() if variant is None else PickUpOptions(grasp_variant=variant)
    )
    selected, success, *_ = action._select_feasible_grasp_variants(
        grasp_xpos,
        torch.zeros(NUM_ENVS, ARM_DOF),
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        options,
        torch.tensor((0.0, 0.0, 1.0)),
    )

    assert options.grasp_variant == "closest"
    assert success.tolist() == [[any(feasible_variants)]] * NUM_ENVS
    if all(feasible_variants):
        expected = start_poses[:, None]
    elif feasible_variants[1]:
        expected = mirrored
    else:
        expected = grasp_xpos
    assert torch.allclose(selected, expected)


@pytest.mark.parametrize("variant", (None, "", "nearest", 0, [], {}))
def test_pick_rejects_invalid_grasp_variant(variant: object) -> None:
    """Invalid variant values fail at the options boundary."""
    with pytest.raises(ValueError, match="grasp_variant must be one of"):
        PickUpOptions(grasp_variant=variant)


def test_pick_forced_grasp_variant_selects_requested_symmetric_frame() -> None:
    """Forced grasp variants bypass the closest-roll preference."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    grasp_xpos = torch.eye(4).repeat(NUM_ENVS, 1, 1, 1)
    grasp_xpos[..., 0, 0] = 0.0
    grasp_xpos[..., 1, 1] = 0.0
    grasp_xpos[..., 0, 1] = -1.0
    grasp_xpos[..., 1, 0] = 1.0
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    start_qpos = torch.zeros(NUM_ENVS, ARM_DOF)
    manipulator = JointPositionTarget("arm", tuple(range(ARM_DOF)))

    def feasible_ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del joint_seed, manipulator
        return (
            torch.ones(poses.shape[:3], dtype=torch.bool),
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = Mock(side_effect=feasible_ik)
    approach_direction = torch.tensor((0.0, 0.0, 1.0))
    original, original_success, *_ = action._select_feasible_grasp_variants(
        grasp_xpos,
        start_qpos,
        object_pose,
        manipulator,
        PickUpOptions(grasp_variant="original"),
        approach_direction,
    )
    mirrored, mirrored_success, *_ = action._select_feasible_grasp_variants(
        grasp_xpos,
        start_qpos,
        object_pose,
        manipulator,
        PickUpOptions(grasp_variant="mirrored"),
        approach_direction,
    )

    assert original_success.all() and mirrored_success.all()
    assert torch.allclose(original, grasp_xpos)
    expected_mirrored = grasp_xpos.clone()
    expected_mirrored[..., :3, 0] *= -1
    expected_mirrored[..., :3, 1] *= -1
    assert torch.allclose(mirrored, expected_mirrored)


@pytest.mark.parametrize("requested_variant", ("original", "mirrored"))
def test_pick_forced_infeasible_variant_does_not_use_feasible_counterpart(
    requested_variant: str,
) -> None:
    """Forced selection reports its own failure even when the other side works."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    grasp_xpos = torch.eye(4).repeat(NUM_ENVS, 1, 1, 1)
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    start_qpos = torch.zeros(NUM_ENVS, ARM_DOF)
    manipulator = JointPositionTarget("arm", tuple(range(ARM_DOF)))
    requested_index = 0 if requested_variant == "original" else 1

    def counterpart_only_ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del joint_seed, manipulator
        success = torch.zeros(poses.shape[:3], dtype=torch.bool)
        success[..., 1 - requested_index] = True
        return success, torch.zeros(*poses.shape[:3], ARM_DOF)

    action._compute_batch_candidate_ik = Mock(side_effect=counterpart_only_ik)
    approach_direction = torch.tensor((0.0, 0.0, 1.0))
    forced_pose, forced_success, *_ = action._select_feasible_grasp_variants(
        grasp_xpos,
        start_qpos,
        object_pose,
        manipulator,
        PickUpOptions(grasp_variant=requested_variant),
        approach_direction,
    )
    default_pose, default_success, *_ = action._select_feasible_grasp_variants(
        grasp_xpos,
        start_qpos,
        object_pose,
        manipulator,
        PickUpOptions(),
        approach_direction,
    )

    expected_mirrored = grasp_xpos.clone()
    expected_mirrored[..., :3, 0] *= -1
    expected_mirrored[..., :3, 1] *= -1
    expected_forced = grasp_xpos if requested_index == 0 else expected_mirrored
    expected_default = expected_mirrored if requested_index == 0 else grasp_xpos
    assert not forced_success.any()
    assert torch.allclose(forced_pose, expected_forced)
    assert default_success.all()
    assert torch.allclose(default_pose, expected_default)


@pytest.mark.parametrize("per_row_approach", [False, True])
def test_pick_candidate_pregrasp_uses_tcp_axis_and_filters_by_world_request(
    per_row_approach,
) -> None:
    """Candidate screening and trajectory generation share one approach frame."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    grasp_xpos = torch.eye(4).repeat(NUM_ENVS, 1, 1, 1)
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    start_qpos = torch.zeros(NUM_ENVS, ARM_DOF)
    manipulator = JointPositionTarget("arm", tuple(range(ARM_DOF)))
    grasp_frame_to_eef = torch.tensor(
        (
            (0.0, 1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )

    def feasible_ik(
        poses: torch.Tensor,
        joint_seed: torch.Tensor,
        manipulator: JointPositionTarget,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del joint_seed, manipulator
        return (
            torch.ones(poses.shape[:3], dtype=torch.bool),
            torch.zeros(*poses.shape[:3], ARM_DOF),
        )

    action._compute_batch_candidate_ik = Mock(side_effect=feasible_ik)
    options = PickUpOptions(
        pre_grasp_distance=0.15,
        grasp_frame_to_eef=grasp_frame_to_eef,
    )
    approach_direction = (
        torch.tensor([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        if per_row_approach
        else torch.tensor((0.0, 0.0, -1.0))
    )

    _, valid, *_ = action._select_feasible_grasp_variants(
        grasp_xpos,
        start_qpos,
        object_pose,
        manipulator,
        options,
        approach_direction,
    )

    pre_grasp_poses = action._compute_batch_candidate_ik.call_args_list[0].args[0]
    torch.testing.assert_close(
        pre_grasp_poses[..., :3, 3],
        torch.tensor((0.0, 0.0, 0.15)).expand(NUM_ENVS, 1, 2, -1),
    )

    expected = torch.ones(NUM_ENVS, 1, dtype=torch.bool)
    if per_row_approach:
        expected[1] = False
    assert torch.equal(valid, expected)


def test_pick_resolves_late_bound_scene_grasp_and_declares_dependency() -> None:
    generator = _motion_generator()
    target_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    target_pose[:, 0, 3] = torch.tensor([0.1, 0.2])
    relative_pose = torch.eye(4)
    relative_pose[2, 3] = 0.05
    semantics = ObjectSemantics(
        affordance=Affordance(),
        geometry={},
        label="late-bound-grasp-object",
        entity_id="target",
    )
    action = _bind_action(generator, PickUp())
    context = _context(scene=_target_scene(target_pose, timestamp=0.0, version=0))

    plan = _plan_action(
        action,
        _invocation(
            action,
            GraspGoal(
                semantics=semantics,
                grasp_xpos=SceneEntityPose(
                    "target",
                    relative_pose=relative_pose,
                ),
            ),
            sample_count=20,
        ),
        context,
    )
    projected = plan.expected_effects.apply(context.task, plan.plan_success)
    expected_grasp = torch.bmm(
        target_pose,
        relative_pose.unsqueeze(0).expand(NUM_ENVS, -1, -1),
    )

    held = projected.get_held_object("arm")
    assert held is not None
    assert torch.allclose(held.grasp_xpos, expected_grasp)
    assert plan.scene_dependencies == ("target",)
    assert plan.scene_dependency_monitor_until == {
        "target": plan.segment("approach").stop
    }


def test_pick_session_replans_when_late_bound_target_moves() -> None:
    generator = _motion_generator()
    initial_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    moved_pose = initial_pose.clone()
    moved_pose[:, 1, 3] = 0.3
    semantics = ObjectSemantics(
        affordance=Affordance(),
        geometry={},
        label="moving-grasp-object",
        entity_id="target",
    )
    engine = AtomicSkillEngine(
        generator,
        control_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.zeros(HAND_DOF),
                grasp=torch.ones(HAND_DOF),
            )
        },
        load_builtins=False,
    )
    action = PickUp()
    engine.register(action)
    _ACTION_ENGINES[id(action)] = engine
    invocation = _invocation(
        action,
        GraspGoal(
            semantics=semantics,
            grasp_xpos=SceneEntityPose("target"),
        ),
        sample_count=20,
    )
    initial_context = _context(
        scene=_target_scene(initial_pose, timestamp=0.0, version=0)
    )
    session = engine.start((invocation,), initial_context)
    session.tick(initial_context)

    recovered = session.tick(
        _context(
            scene=_target_scene(moved_pose, timestamp=0.1, version=1),
            timestamp=0.1,
        )
    )

    event_kinds = {event.kind for event in recovered.events}
    assert ExecutionEventKind.DYNAMIC_GOAL_CHANGED in event_kinds
    assert ExecutionEventKind.REPLANNED in event_kinds


@pytest.mark.parametrize(
    ("waypoint_offset", "expects_replan"),
    ((-1, True), (0, False)),
)
def test_pick_scene_monitoring_window_is_exclusive_at_close_boundary(
    waypoint_offset: int,
    expects_replan: bool,
) -> None:
    """External motion replans before close, while grasp-induced motion does not."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    engine = _ACTION_ENGINES[id(action)]
    initial_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    moved_pose = initial_pose.clone()
    moved_pose[:, 1, 3] = 0.3
    invocation = _invocation(
        action,
        GraspGoal(
            semantics=_semantics(entity_id="target"),
            grasp_xpos=torch.eye(4),
        ),
        sample_count=20,
    )
    task_state = TaskState.empty(batch_size=NUM_ENVS, device="cpu")
    qpos = torch.zeros(NUM_ENVS, ROBOT_DOF)

    def context_at(
        pose: torch.Tensor,
        *,
        timestamp: float,
        version: int,
    ) -> PlanningContext:
        return PlanningContext(
            robot=RobotObservation(
                timestamp=timestamp,
                qpos=qpos,
                qvel=torch.zeros_like(qpos),
            ),
            task=task_state,
            scene=_target_scene(pose, timestamp=timestamp, version=version),
            env_ids=torch.arange(NUM_ENVS),
            control_dt=CONTROL_DT,
        )

    session = engine.start(
        (invocation,), context_at(initial_pose, timestamp=0.0, version=0)
    )
    tick = session.tick(context_at(initial_pose, timestamp=0.0, version=0))
    close_start = session.plan_attempts[0].plan.segment("close").start
    commands_to_issue = close_start + waypoint_offset
    issued = 1
    while issued < commands_to_issue:
        assert tick.command is not None
        for command in tick.command.commands:
            assert isinstance(command.target, JointPositionTarget)
            assert isinstance(command.payload, JointPositionPayload)
            qpos[:, list(command.target.joint_ids)] = command.payload.positions
        tick = session.tick(
            context_at(
                initial_pose,
                timestamp=0.04 * issued,
                version=0,
            )
        )
        issued += 1

    assert tick.command is not None
    for command in tick.command.commands:
        assert isinstance(command.target, JointPositionTarget)
        assert isinstance(command.payload, JointPositionPayload)
        qpos[:, list(command.target.joint_ids)] = command.payload.positions
    moved = session.tick(
        context_at(
            moved_pose,
            timestamp=0.04 * commands_to_issue,
            version=1,
        )
    )

    event_kinds = {event.kind for event in moved.events}
    assert (ExecutionEventKind.DYNAMIC_GOAL_CHANGED in event_kinds) is expects_replan
    assert (ExecutionEventKind.REPLANNED in event_kinds) is expects_replan
    assert len(session.plan_attempts) == (2 if expects_replan else 1)


def test_pick_uses_selected_control_part_for_state_and_commands() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    invocation = SkillInvocation(
        skill_id="pick_up",
        goal=GraspGoal(
            semantics=_semantics(entity_id="target"),
            grasp_xpos=torch.eye(4),
        ),
        binding=_binding(
            action,
            motion="alternate_arm",
            grasp="alternate_hand",
        ),
        motion_policy=MotionPolicy(sample_count=20),
    )
    context = _context(
        scene=_target_scene(
            torch.eye(4).repeat(NUM_ENVS, 1, 1),
            timestamp=0.0,
            version=0,
        )
    )

    request = action.resolve_request(invocation)
    plan = action.plan(request, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    assert projected.get_held_object("alternate_arm") is not None
    assert projected.get_held_object("arm") is None
    assert {target.target_id for target in plan.commands.targets} == {
        "alternate_arm",
        "alternate_hand",
    }
    assert plan.tracking is not None
    assert all(
        {setpoint.endpoint_key for setpoint in frame.setpoints}
        == {("primary", "motion")}
        for frame in plan.tracking.frames
    )


def test_press_closes_hand_without_changing_projected_attachment() -> None:
    semantics = ObjectSemantics(
        affordance=PressAffordance(
            press_axis=torch.tensor([1.0, 0.0, 0.0]),
            press_position=(0.0, 0.0, 0.0),
        ),
        geometry={},
        label="button",
        entity_id="button",
    )
    held = _held(semantics)
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": held},
    )
    action = _bind_action(
        _motion_generator(),
        Press(default_options=PressOptions(hand_interp_steps=4)),
    )

    plan = _plan_action(
        action,
        _invocation(
            action,
            PressGoal(semantics, torch.eye(4)),
            sample_count=12,
        ),
        _context(task),
    )
    projected = plan.expected_effects.apply(task, plan.plan_success)

    assert torch.all(_joint_command_positions(plan, "hand")[:, -1] == 1.0)
    projected_held = projected.get_held_object("arm")
    assert projected_held is not None
    assert projected_held.semantics is held.semantics
    assert torch.equal(projected_held.object_to_eef, held.object_to_eef)


@pytest.mark.parametrize(
    ("sample_count", "hand_interp_steps"),
    [(24, 3), (256, 20)],
    ids=["compact", "microwave"],
)
def test_twist_plans_six_segments_from_articulation_link(
    sample_count: int, hand_interp_steps: int
) -> None:
    affordance = TwistAffordance(
        grasp_position=(2.0, 0.0, 0.0),
    )
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry=_automatic_twist_geometry(),
        label="knob",
        entity_id="knob",
    )
    generator = _motion_generator()
    action = _bind_action(generator, Twist())

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="twist",
            goal=TwistGoal(semantics, torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=sample_count),
            skill_options=TwistOptions(hand_interp_steps=hand_interp_steps),
        ),
        _context(),
    )

    assert plan.plan_success.tolist() == [True, True]
    trajectory = _joint_trajectory(plan)
    assert trajectory.positions.shape == (NUM_ENVS, sample_count, ROBOT_DOF)
    assert [segment.name for segment in plan.segments] == [
        "approach",
        "reach",
        "close",
        "twist",
        "open",
        "retract",
    ]
    assert torch.all(
        trajectory.positions[:, plan.segment("close").stop - 1, ARM_DOF:] == 1.0
    )
    assert torch.all(
        trajectory.positions[:, plan.segment("open").stop - 1, ARM_DOF:] == 0.0
    )
    assert torch.allclose(
        affordance.twist_axis,
        AUTOMATIC_TWIST_JOINT_AXIS_UNIT,
        atol=1.0e-6,
    )
    assert affordance.require_axis_origin() == pytest.approx(
        tuple(float(value) for value in AUTOMATIC_TWIST_AXIS_ORIGIN)
    )
    first_target = generator.robot.compute_ik.call_args_list[0].kwargs["pose"]
    grasp_pose = affordance.get_grasp_pose(torch.eye(4).repeat(NUM_ENVS, 1, 1))
    expected_pre_grasp_position = (
        grasp_pose[:, :3, 3] - grasp_pose[:, :3, 2] * TwistOptions().pre_grasp_distance
    )
    assert torch.allclose(first_target[:, :3, 3], expected_pre_grasp_position)


@pytest.mark.parametrize(
    ("sample_count", "hand_interp_steps"),
    [(24, 3), (256, 20)],
    ids=["compact", "full"],
)
def test_twist_plans_from_explicit_rigid_object_pose_snapshot(
    sample_count: int, hand_interp_steps: int
) -> None:
    semantics = ObjectSemantics(
        affordance=TwistAffordance(
            grasp_position=(0.0, 0.0, 0.0),
            axis_origin=(0.0, 0.0, 0.0),
            twist_axis=torch.tensor([0.0, 1.0, 0.0]),
        ),
        geometry={},
        label="rigid-knob",
        entity_id="rigid-knob",
    )

    action = _bind_action(_motion_generator(), Twist())
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="twist",
            goal=TwistGoal(semantics, torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=sample_count),
            skill_options=TwistOptions(hand_interp_steps=hand_interp_steps),
        ),
        _context(),
    )

    assert plan.plan_success.tolist() == [True, True]


def test_twist_rotates_grasp_about_geometry_derived_joint_axis_origin() -> None:
    action = _bind_action(_motion_generator(), Twist())
    affordance = TwistAffordance(grasp_position=(2.0, 0.0, 0.0))
    ObjectSemantics(
        affordance=affordance,
        geometry=_automatic_twist_geometry(),
        label="knob",
        entity_id="knob",
    )
    target_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    grasp_pose = target_pose.clone()
    grasp_pose[:, 0, 3] = 2.0

    twisted = action._twisted_grasp_poses(
        target_pose,
        grasp_pose,
        affordance.twist_axis,
        affordance.require_axis_origin(),
        math.pi / 2,
        4,
    )

    assert torch.allclose(
        twisted[:, -1, :3, 3],
        torch.tensor([5.0 / 12.0, 17.0 / 12.0, 1.0 / 3.0]).expand(NUM_ENVS, -1),
        atol=1.0e-6,
    )


@pytest.mark.parametrize(
    ("goal_factory", "affordance"),
    (
        (
            PressGoal,
            PressAffordance(
                press_axis=torch.tensor([1.0, 0.0, 0.0]),
                press_position=(0.0, 0.0, 0.0),
            ),
        ),
        (
            SlideGoal,
            SlideAffordance(
                mesh_vertices=torch.zeros(3, 3),
                mesh_triangles=torch.tensor([[0, 1, 2]]),
            ),
        ),
        (
            lambda semantics, target_pose: OpenDoorGoal(
                semantics,
                target_pose,
                open_fraction=0.5,
            ),
            OpenDoorAffordance(
                mesh_vertices=torch.tensor(
                    [[0.9, 0.0, 0.0], [1.1, 0.0, 0.0], [1.0, 0.1, 0.0]]
                ),
                mesh_triangles=torch.tensor([[0, 1, 2]]),
                rotation_axis=torch.tensor([0.0, 0.0, 1.0]),
                axis_origin=(0.0, 0.0, 0.0),
                joint_name="door_hinge",
            ),
        ),
        (
            TwistGoal,
            TwistAffordance(
                grasp_position=(0.0, 0.0, 0.0),
                axis_origin=(0.0, 0.0, 0.0),
            ),
        ),
    ),
)
def test_interaction_goal_collects_target_scene_dependency(
    goal_factory,
    affordance,
) -> None:
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        entity_id="target",
        label="target",
    )
    goal = goal_factory(semantics, SceneEntityPose("target-link"))

    assert collect_scene_dependencies(goal) == ("target-link",)


def test_open_loop_interaction_primitives_are_explicitly_described() -> None:
    assert Press.descriptor().open_loop is True
    assert Slide.descriptor().open_loop is True
    assert OpenDoor.descriptor().open_loop is True
    assert Twist.descriptor().open_loop is True


def test_twist_session_replans_when_scene_target_moves() -> None:
    generator = _motion_generator()
    engine = AtomicSkillEngine(
        generator,
        control_profiles={
            "hand": ControlPartCommandProfile.joint_positions(
                open=torch.zeros(HAND_DOF),
                grasp=torch.ones(HAND_DOF),
            )
        },
        load_builtins=False,
    )
    action = Twist()
    engine.register(action)
    semantics = ObjectSemantics(
        affordance=TwistAffordance(
            grasp_position=(0.0, 0.0, 0.0),
            axis_origin=(0.0, 0.0, 0.0),
        ),
        geometry={},
        label="moving-knob",
        entity_id="moving-knob",
    )
    invocation = SkillInvocation(
        skill_id="twist",
        goal=TwistGoal(semantics, SceneEntityPose("target")),
        binding=engine.bind_control_parts(
            "twist",
            {"primary": {"motion": "arm", "grasp": "hand"}},
        ),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=TwistOptions(hand_interp_steps=3),
    )
    initial_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    initial_context = _context(
        scene=_target_scene(initial_pose, timestamp=0.0, version=0)
    )
    session = engine.start((invocation,), initial_context)
    session.tick(initial_context)
    moved_pose = initial_pose.clone()
    moved_pose[:, 1, 3] = 0.3

    recovered = session.tick(
        _context(
            scene=_target_scene(moved_pose, timestamp=0.1, version=1),
            timestamp=0.1,
        )
    )

    event_kinds = {event.kind for event in recovered.events}
    assert ExecutionEventKind.DYNAMIC_GOAL_CHANGED in event_kinds
    assert ExecutionEventKind.REPLANNED in event_kinds


@pytest.mark.parametrize(
    ("direction", "expected_segments", "translation_sign"),
    (
        ("pull", ["approach", "reach", "close", "pull", "open"], -1.0),
        (
            "push",
            ["approach", "reach", "close", "push", "open", "return"],
            1.0,
        ),
    ),
)
@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("release_failure", [False, True])
def test_slide_plans_expected_segments(
    direction: Literal["pull", "push"],
    expected_segments: list[str],
    translation_sign: float,
    calibrated: bool,
    release_failure: bool,
) -> None:
    vertices = torch.tensor(
        [
            [-0.1, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    link_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    affordance = SlideAffordance(
        mesh_vertices=vertices,
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        translation_axis=torch.tensor([0.0, -1.0, 0.0]),
    )
    grasp_calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def sample_grasp(
        *,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
        **_: object,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        grasp_calls.append((obj_poses, approach_direction))
        return [(torch.eye(4).unsqueeze(0), torch.zeros(1)) for _ in range(NUM_ENVS)]

    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="drawer_handle",
        entity_id="drawer_handle",
    )
    generator = _motion_generator()
    action = _bind_action(generator, Slide())
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(side_effect=sample_grasp)
    options = SlideOptions(
        direction=direction,
        hand_interp_steps=3,
        approach_distance=0.1,
        translation_distance=0.15,
        **(
            {
                "approach_along_grasp_axis": True,
                "preshape_fraction": 0.85,
                "release_retreat_distance": 0.04,
            }
            if calibrated
            else {}
        ),
    )
    if calibrated and release_failure:
        original_plan = action._plan_pose_segment

        def fail_release(*args, **kwargs):
            success, positions = original_plan(*args, **kwargs)
            if args[4] == options.hand_interp_steps:
                success = success.clone()
                success[1] = False
            return success, positions

        action._plan_pose_segment = fail_release

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="slide",
            goal=SlideGoal(semantics, SceneEntityPose("target")),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=options,
        ),
        _context(scene=_target_scene(link_pose, timestamp=0.0, version=0)),
    )

    trajectory = _joint_trajectory(plan)
    assert plan.plan_success.tolist() == [True, not (calibrated and release_failure)]
    assert plan.scene_dependencies == ("target",)
    assert plan.scene_dependency_end_segment == "reach"
    assert trajectory.positions.shape == (NUM_ENVS, 24, ROBOT_DOF)
    assert [segment.name for segment in plan.segments] == expected_segments
    assert torch.all(
        trajectory.positions[
            plan.plan_success, plan.segment("close").stop - 1, ARM_DOF:
        ]
        == 1.0
    )
    assert torch.all(
        trajectory.positions[:, plan.segment("open").stop - 1, ARM_DOF:] == 0.0
    )
    assert len(grasp_calls) == 1
    assert torch.equal(grasp_calls[0][0], link_pose)
    assert torch.allclose(
        grasp_calls[0][1],
        torch.tensor([0.0, -1.0, 0.0]).expand(NUM_ENVS, -1),
    )
    planned_targets = _cartesian_targets(generator)
    expected_axis = torch.tensor([0.0, -1.0, 0.0])
    approach_axis = torch.tensor([0.0, 0.0, 1.0])
    motion_lengths = Slide._motion_segment_lengths(
        24,
        options.hand_interp_steps,
        direction=direction,
    )
    assert torch.allclose(
        planned_targets[0][:, :3, 3],
        -approach_axis.expand(NUM_ENVS, -1) * options.approach_distance,
    )
    reach_stop = 1 + motion_lengths[1] - 1
    assert torch.allclose(
        planned_targets[reach_stop - 1][:, :3, 3],
        torch.zeros(NUM_ENVS, 3),
    )
    translate_stop = reach_stop + motion_lengths[2] - 1
    translated_targets = torch.stack(
        [pose[:, :3, 3] for pose in planned_targets[reach_stop:translate_stop]],
        dim=1,
    )
    assert torch.allclose(
        translated_targets[:, -1],
        expected_axis.expand(NUM_ENVS, -1)
        * (translation_sign * options.translation_distance),
    )
    orthogonal = (
        translated_targets
        - (translated_targets * expected_axis).sum(dim=-1, keepdim=True) * expected_axis
    )
    assert torch.allclose(orthogonal, torch.zeros_like(orthogonal), atol=1.0e-6)
    if calibrated:
        eligible = plan.plan_success
        for segment in ("approach", "reach"):
            assert torch.allclose(
                trajectory.positions[
                    eligible, plan.segment(segment).stop - 1, ARM_DOF:
                ],
                torch.full_like(trajectory.positions[eligible, 0, ARM_DOF:], 0.85),
            )
        assert torch.allclose(
            trajectory.positions[eligible, 0, ARM_DOF:],
            _context().robot.qpos[eligible, ARM_DOF:],
        )
        release_end = translated_targets[:, -1].clone()
        release_end[:, 2] -= options.release_retreat_distance
        assert torch.allclose(
            planned_targets[translate_stop + options.hand_interp_steps - 2][:, :3, 3],
            release_end,
        )
    if direction == "push":
        return_axis = approach_axis if calibrated else expected_axis
        assert torch.allclose(
            planned_targets[-1][:, :3, 3],
            -return_axis.expand(NUM_ENVS, -1) * options.approach_distance,
        )


def test_slide_push_screens_rail_return_after_release_before_selecting_grasp() -> None:
    motion = _motion_generator()
    action = _bind_action(motion, Slide())
    rail = torch.tensor([0.0, 0.0, 1.0])
    grasps = torch.eye(4).repeat(2, 1, 1)
    grasps[:, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([0.0, math.radians(15.0), 0.0])
    )
    grasps[1, 0, 3] = 0.05
    _GRASP_GENERATORS[id(action)].validated_labels = Mock(
        return_value=(grasps, torch.arange(2).expand(NUM_ENVS, -1), "handle")
    )
    options = SlideOptions(
        direction="push", hand_interp_steps=3, release_retreat_distance=0.04
    )
    release_z = (
        options.translation_distance
        - options.release_retreat_distance * grasps[0, 2, 2]
    )

    def ik(pose, joint_seed, **kwargs):
        xyz = pose[:, :3, 3]
        joints = joint_seed.clone()
        # The retreat puts the arm on the IK branch needed for the return.
        # Only the second handle grasp can reach its rail-axis return on that branch.
        joints[torch.isclose(xyz[:, 2], release_z), 0] = 1.0
        at_return = torch.isclose(xyz[:, 2], xyz.new_tensor(-options.approach_distance))
        second_grasp = torch.isclose(xyz[:, 0], grasps[1, 0, 3])
        valid = ~at_return | (second_grasp & (joint_seed[:, 0] == 1.0))
        return valid, joints

    motion.robot.compute_ik.side_effect = ik
    affordance = SlideAffordance(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        translation_axis=rail,
    )
    goal = SlideGoal(
        ObjectSemantics(affordance=affordance, geometry={}, entity_id="handle"),
        torch.eye(4),
    )
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="slide",
            goal=goal,
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=options,
        ),
        _context(),
    )

    assert plan.plan_success.all()
    assert (
        plan.diagnostics.metadata["affordance_sample"]["grasp"]["candidate_ids"]
        == [1] * NUM_ENVS
    )


def test_slide_expands_hand_opening_to_match_longer_release_trajectory() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, Slide())
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (torch.eye(4).unsqueeze(0), torch.zeros(1)) for _ in range(NUM_ENVS)
        ]
    )
    original_plan = action._plan_pose_segment

    def expand_release(*args, **kwargs):
        success, positions = original_plan(*args, **kwargs)
        if args[4] == 3:
            positions = torch.cat(
                [positions, positions[:, -1:].expand(-1, 2, -1)],
                dim=1,
            )
        return success, positions

    action._plan_pose_segment = expand_release
    semantics = ObjectSemantics(
        affordance=SlideAffordance(
            mesh_vertices=torch.zeros(3, 3),
            mesh_triangles=torch.tensor([[0, 1, 2]]),
            translation_axis=torch.tensor([0.0, -1.0, 0.0]),
        ),
        geometry={},
        entity_id="handle",
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="slide",
            goal=SlideGoal(semantics, torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=SlideOptions(
                hand_interp_steps=3,
                release_retreat_distance=0.04,
            ),
        ),
        _context(),
    )

    trajectory = _joint_trajectory(plan)
    open_segment = plan.segment("open")
    assert open_segment.stop - open_segment.start == 5
    assert trajectory.positions.shape[1] == 26
    assert torch.all(
        trajectory.positions[:, plan.segment("open").stop - 1, ARM_DOF:] == 0.0
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"preshape_fraction": -0.1},
        {"preshape_fraction": 1.1},
        {"preshape_fraction": float("nan")},
        {"preshape_fraction": True},
        {"release_retreat_distance": -0.01},
        {"release_retreat_distance": float("inf")},
        {"release_retreat_distance": True},
        {"release_retreat_distance": 0.04, "hand_interp_steps": 1},
        {"approach_along_grasp_axis": "yes"},
    ],
)
def test_slide_rejects_invalid_clearance_options(kwargs: dict) -> None:
    with pytest.raises((ValueError, TypeError)):
        SlideOptions(**kwargs)


@pytest.mark.parametrize(
    "target_position,positions,direction",
    [(0.2, [0.0, 0.1], "push"), (0.0, [0.2, 0.1], "pull"), (0.2, [0.2, 0.1], "push")],
)
@pytest.mark.parametrize("axis_sign", [1, -1])
def test_slide_joint_target_uses_fresh_row_local_motion(
    target_position: float, positions: list[float], direction: str, axis_sign: int
) -> None:
    if axis_sign == -1:
        direction = "pull" if direction == "push" else "push"
    affordance = SlideAffordance(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        translation_axis=torch.tensor([0.0, 1.0, 0.0]),
        joint_name="drawer_joint",
        joint_limits=(0.0, 0.3),
    )
    generator = _motion_generator()
    action = _bind_action(generator, Slide())
    goal = SlideGoal(
        ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"),
        SceneEntityPose("target"),
        joint_target=SlideJointTarget(
            "drawer", "drawer_joint", target_position, axis_sign=axis_sign
        ),
    )
    scene = replace(
        _target_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1), timestamp=0.0, version=0),
        articulation_joints={
            ("drawer", "drawer_joint"): ObservedArticulationJointState(
                torch.tensor(positions)[:, None]
            )
        },
    )
    options = SlideOptions(
        direction="pull", translation_distance=0.15, hand_interp_steps=3
    )
    invocation = SkillInvocation(
        skill_id="slide",
        goal=goal,
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=options,
    )
    plan = _plan_action(action, invocation, _context(scene=scene))
    assert plan.plan_success.tolist() == [True, True]
    assert direction in [s.name for s in plan.segments]
    assert plan.diagnostics.metadata["joint_target"]["position"] == target_position
    assert (
        plan.diagnostics.metadata["affordance_sample"]["grasp"]["key"] == "slide:grasp"
    )
    lengths = Slide._motion_segment_lengths(24, 3, direction=direction)
    poses = _cartesian_targets(generator)
    endpoint = poses[lengths[1] + lengths[2] - 2]
    active = torch.tensor(positions) != target_position
    assert torch.allclose(
        endpoint[active, 1, 3],
        (target_position - torch.tensor(positions)[active]) * axis_sign,
        atol=1e-6,
    )
    reached = ~active
    assert plan.diagnostics.metadata["joint_target"] == {
        "articulation_id": "drawer",
        "joint_name": "drawer_joint",
        "position": target_position,
        "already_satisfied": reached.tolist(),
    }
    assert "grasp" in plan.diagnostics.metadata["affordance_sample"]
    assert torch.equal(
        plan.joint_trajectory.positions[reached],
        torch.zeros_like(plan.joint_trajectory.positions[reached]),
    )
    assert options.translation_distance == 0.15 and options.direction == "pull"
    # A fresh planning snapshot changes remaining motion without mutating the goal.
    advanced = replace(
        scene,
        articulation_joints={
            ("drawer", "drawer_joint"): ObservedArticulationJointState(
                torch.full((NUM_ENVS, 1), target_position)
            )
        },
    )
    held = _plan_action(action, invocation, _context(scene=advanced))
    assert held.plan_success.all()
    assert [s.name for s in held.segments] == ["already_satisfied"]
    assert held.diagnostics.metadata["joint_target"]["already_satisfied"] == [
        True,
        True,
    ]
    assert "affordance_sample" not in held.diagnostics.metadata


@pytest.mark.parametrize(
    "case", ["missing", "wrong_joint", "outside", "stale", "mixed"]
)
def test_slide_joint_target_rejects_incompatible_binding_before_ik(case: str) -> None:
    affordance = SlideAffordance(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        joint_name="joint",
        joint_limits=(0.0, 0.3),
    )
    target = SlideJointTarget(
        "drawer",
        "other" if case == "wrong_joint" else "joint",
        0.4 if case == "outside" else 0.1,
        axis_sign=1,
    )
    scene = replace(
        SceneSnapshot.empty(),
        timestamp=1.0 if case == "stale" else 0.0,
        articulation_joints=(
            {}
            if case == "missing"
            else {
                ("drawer", "joint"): ObservedArticulationJointState(
                    torch.tensor([[0.0], [0.2 if case == "mixed" else 0.0]])
                )
            }
        ),
    )
    generator = _motion_generator()
    action = _bind_action(generator, Slide())
    invocation = SkillInvocation(
        skill_id="slide",
        goal=SlideGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"),
            torch.eye(4),
            joint_target=target,
        ),
        binding=_binding(action),
    )
    with pytest.raises(ValueError):
        _plan_action(action, invocation, _context(scene=scene))
    generator.robot.compute_ik.assert_not_called()


def test_slide_satisfied_joint_target_still_resolves_scene_pose() -> None:
    affordance = SlideAffordance(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        joint_name="joint",
        joint_limits=(0.0, 0.3),
    )
    generator = _motion_generator()
    action = _bind_action(generator, Slide())
    invocation = SkillInvocation(
        skill_id="slide",
        goal=SlideGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"),
            SceneEntityPose("missing"),
            joint_target=SlideJointTarget("drawer", "joint", 0.2, axis_sign=1),
        ),
        binding=_binding(action),
    )
    scene = replace(
        SceneSnapshot.empty(),
        articulation_joints={
            ("drawer", "joint"): ObservedArticulationJointState(
                torch.full((NUM_ENVS, 1), 0.2)
            )
        },
    )
    with pytest.raises(KeyError, match="missing"):
        _plan_action(action, invocation, _context(scene=scene))
    generator.robot.compute_ik.assert_not_called()


@pytest.mark.parametrize("case", ["invalid_observation", "sampler_failure"])
def test_slide_joint_target_preserves_reached_rows_when_other_rows_fail(
    case: str,
) -> None:
    affordance = SlideAffordance(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        joint_name="joint",
        joint_limits=(0.0, 0.3),
    )
    generator = _motion_generator()
    action = _bind_action(generator, Slide())
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[(torch.empty(0, 4, 4), torch.empty(0)) for _ in range(NUM_ENVS)]
    )
    scene = replace(
        SceneSnapshot.empty(),
        articulation_joints={
            ("drawer", "joint"): ObservedArticulationJointState(
                torch.tensor([[0.2], [0.0]]),
                valid_mask=torch.tensor([True, case != "invalid_observation"]),
            )
        },
    )
    invocation = SkillInvocation(
        skill_id="slide",
        goal=SlideGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"),
            torch.eye(4),
            joint_target=SlideJointTarget("drawer", "joint", 0.2, axis_sign=1),
        ),
        binding=_binding(action),
    )
    plan = _plan_action(action, invocation, _context(scene=scene))
    assert plan.plan_success.tolist() == [True, False]
    assert plan.diagnostics.metadata["joint_target"]["already_satisfied"] == [
        True,
        False,
    ]
    assert torch.equal(
        plan.joint_trajectory.positions,
        torch.zeros_like(plan.joint_trajectory.positions),
    )
    generator.robot.compute_ik.assert_not_called()


def test_slide_holds_failed_environment() -> None:
    affordance = SlideAffordance(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        translation_axis=torch.tensor([0.0, -1.0, 0.0]),
    )
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="drawer_handle",
        entity_id="drawer_handle",
    )
    generator = _motion_generator()

    def successful_ik(
        pose: torch.Tensor | None = None,
        name: str | None = None,
        joint_seed: torch.Tensor | None = None,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert joint_seed is not None
        return torch.ones(NUM_ENVS, dtype=torch.bool), torch.ones_like(joint_seed)

    generator.robot.compute_ik.side_effect = successful_ik
    action = _bind_action(generator, Slide())
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (torch.eye(4).unsqueeze(0), torch.zeros(1)),
            (torch.empty(0, 4, 4), torch.empty(0)),
        ]
    )
    context = _context()

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="slide",
            goal=SlideGoal(semantics, torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=18),
            skill_options=SlideOptions(hand_interp_steps=3),
        ),
        context,
    )

    assert plan.plan_success.tolist() == [True, False]
    trajectory = _joint_trajectory(plan)
    assert not torch.allclose(trajectory.positions[0], context.robot.qpos[0])
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).expand(18, -1),
    )


def test_slide_fk_path_remains_on_translation_axis() -> None:
    generator = _motion_generator()

    def position_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qpos = joint_seed.clone()
        qpos[:, :3] = pose[:, :3, 3]
        return torch.ones(NUM_ENVS, dtype=torch.bool), qpos

    def position_fk(
        qpos: torch.Tensor,
        name: str,
        to_matrix: bool,
    ) -> torch.Tensor:
        pose = torch.eye(4).repeat(qpos.shape[0], 1, 1)
        pose[:, :3, 3] = qpos[:, :3]
        return pose

    generator.robot.compute_ik.side_effect = position_ik
    generator.robot.compute_fk.side_effect = position_fk
    affordance = SlideAffordance(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        translation_axis=torch.tensor([0.0, -1.0, 0.0]),
    )
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        entity_id="handle",
        label="handle",
    )
    action = _bind_action(generator, Slide())
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (torch.eye(4).unsqueeze(0), torch.zeros(1)) for _ in range(NUM_ENVS)
        ]
    )
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="slide",
            goal=SlideGoal(semantics, torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=SlideOptions(direction="pull", hand_interp_steps=3),
        ),
        _context(),
    )

    pull_segment = plan.segment("pull")
    arm_path = _joint_trajectory(plan).positions[
        :, pull_segment.start : pull_segment.stop, :ARM_DOF
    ]
    fk_path = position_fk(arm_path.reshape(-1, ARM_DOF), "arm", True).reshape(
        NUM_ENVS, -1, 4, 4
    )
    positions = fk_path[:, :, :3, 3]
    axis = torch.tensor([0.0, -1.0, 0.0])
    orthogonal = positions - (positions * axis).sum(dim=-1, keepdim=True) * axis
    assert torch.allclose(orthogonal, torch.zeros_like(orthogonal), atol=1.0e-6)


def test_push_object_plans_contact_and_target_directed_planar_motion() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, PushObject())
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = torch.tensor([0.4, 0.5])
    object_pose[1, :3, :3] = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
    target_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    target_pose[:, 0, 3] = object_pose[:, 0, 3]
    target_pose[:, 1, 3] += torch.tensor([0.12, -0.12])
    scene = SceneSnapshot(
        timestamp=0.0,
        version=0,
        entities={
            "utensil": EntityState(object_pose),
            "slot": EntityState(target_pose),
        },
    )
    options = PushObjectOptions(
        hand_interp_steps=3,
        approach_height=0.1,
        retract_height=0.08,
        contact_distance=0.03,
        push_overshoot=0.02,
        object_contact_offset=torch.tensor([-0.05, 0.0, 0.0]),
        support_frame_planar_contact_offset=torch.tensor([-0.05, 0.0, 0.0]),
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="push_object",
            goal=PushObjectGoal(
                _semantics(entity_id="utensil"),
                SceneEntityPose("slot"),
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=options,
        ),
        _context(scene=scene),
    )

    assert plan.plan_success.tolist() == [True, True]
    assert plan.expected_effects.is_empty
    assert plan.scene_dependencies == ("slot", "utensil")
    assert [segment.name for segment in plan.segments] == [
        "close",
        "approach",
        "contact",
        "push",
        "retract",
    ]
    trajectory = _joint_trajectory(plan)
    assert trajectory.positions.shape == (NUM_ENVS, 24, ROBOT_DOF)
    assert torch.all(
        trajectory.positions[:, plan.segment("close").stop - 1, ARM_DOF:] == 1.0
    )

    planned_targets = _cartesian_targets(generator)
    motion_lengths = PushObject._motion_segment_lengths(
        24,
        options.hand_interp_steps,
    )
    contact_stop = 1 + motion_lengths[1] - 1
    push_stop = contact_stop + motion_lengths[2] - 1
    expected_direction = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    expected_contact = torch.tensor([[0.35, -0.03, 0.0], [0.45, 0.03, 0.0]])
    expected_pushed = expected_contact + expected_direction * 0.14
    assert torch.allclose(
        planned_targets[0][:, :3, 3],
        expected_contact + torch.tensor([0.0, 0.0, 0.1]),
    )
    assert torch.allclose(
        planned_targets[contact_stop - 1][:, :3, 3],
        expected_contact,
    )
    assert torch.allclose(
        planned_targets[push_stop - 1][:, :3, 3],
        expected_pushed,
    )
    assert torch.allclose(
        planned_targets[-1][:, :3, 3],
        expected_pushed + torch.tensor([0.0, 0.0, 0.08]),
    )


def test_push_object_contact_can_follow_the_nearest_target_face() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, PushObject())
    yaw = math.radians(20.0)
    rotation = torch.tensor(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, :3, :3] = rotation
    object_pose[:, 0, 3] = 0.4
    target_pose = object_pose.clone()
    target_pose[:, 1, 3] += 0.12
    scene = SceneSnapshot(
        timestamp=0.0,
        version=0,
        entities={
            "utensil": EntityState(object_pose),
            "slot": EntityState(target_pose),
        },
    )
    options = PushObjectOptions(
        hand_interp_steps=3,
        contact_distance=0.03,
        contact_along_target_face=True,
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="push_object",
            goal=PushObjectGoal(
                _semantics(entity_id="utensil"),
                SceneEntityPose("slot"),
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=options,
        ),
        _context(scene=scene),
    )

    assert plan.plan_success.tolist() == [True, True]
    planned_targets = _cartesian_targets(generator)
    motion_lengths = PushObject._motion_segment_lengths(24, options.hand_interp_steps)
    contact_stop = 1 + motion_lengths[1] - 1
    push_stop = contact_stop + motion_lengths[2] - 1
    # Behind the rotated face nearest the push, not straight back along it.
    expected_contact = object_pose[:, :3, 3] - rotation[:, 1] * 0.03
    assert torch.allclose(planned_targets[contact_stop - 1][:, :3, 3], expected_contact)
    assert torch.allclose(
        planned_targets[push_stop - 1][:, :3, 3],
        expected_contact + torch.tensor([0.0, 0.12, 0.0]),
    )
    with pytest.raises(TypeError, match="contact_along_target_face"):
        PushObjectOptions(contact_along_target_face=1)


def test_push_object_holds_rows_without_a_planar_displacement() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, PushObject())
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    target_pose = object_pose.clone()
    target_pose[1, 1, 3] = 0.1
    scene = SceneSnapshot(
        timestamp=0.0,
        version=0,
        entities={
            "utensil": EntityState(object_pose),
            "slot": EntityState(target_pose),
        },
    )
    context = _context(scene=scene)

    plan = _plan_action(
        action,
        _invocation(
            action,
            PushObjectGoal(
                _semantics(entity_id="utensil"),
                SceneEntityPose("slot"),
            ),
        ),
        context,
    )

    assert plan.plan_success.tolist() == [False, True]
    trajectory = _joint_trajectory(plan)
    assert torch.allclose(
        trajectory.positions[0],
        context.robot.qpos[0].unsqueeze(0).expand(trajectory.waypoint_count, -1),
    )


def test_push_object_short_circuits_within_completion_tolerance() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, PushObject())
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    target_pose = object_pose.clone()
    target_pose[:, 1, 3] = 0.02
    scene = SceneSnapshot(
        timestamp=0.0,
        version=0,
        entities={
            "utensil": EntityState(object_pose),
            "slot": EntityState(target_pose),
        },
    )
    context = _context(scene=scene)

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="push_object",
            goal=PushObjectGoal(
                _semantics(entity_id="utensil"),
                SceneEntityPose("slot"),
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=PushObjectOptions(completion_tolerance=0.03),
        ),
        context,
    )

    assert plan.plan_success.tolist() == [True, True]
    generator.robot.compute_ik.assert_not_called()
    trajectory = _joint_trajectory(plan)
    assert torch.allclose(
        trajectory.positions,
        context.robot.qpos.unsqueeze(1).expand_as(trajectory.positions),
    )


def test_push_object_options_own_calibration_tensors() -> None:
    contact_offset = torch.tensor([-0.05, 0.0, 0.0])
    support_offset = torch.tensor([-0.04, 0.0, 0.0])
    calibration = torch.eye(4)
    tool_calibration = PushObjectToolCalibration(
        control_part="alternate_arm",
        contact_frame_to_eef=calibration,
        contact_distance=0.08,
    )
    options = PushObjectOptions(
        object_contact_offset=contact_offset,
        support_frame_planar_contact_offset=support_offset,
        contact_frame_to_eef=calibration,
        tool_calibrations=(tool_calibration,),
    )

    contact_offset[0] = 9.0
    support_offset[0] = 9.0
    calibration[0, 3] = 9.0
    tool_calibration.contact_frame_to_eef[1, 3] = 9.0

    assert torch.equal(
        options.object_contact_offset,
        torch.tensor([-0.05, 0.0, 0.0]),
    )
    assert torch.equal(
        options.support_frame_planar_contact_offset,
        torch.tensor([-0.04, 0.0, 0.0]),
    )
    assert torch.equal(options.contact_frame_to_eef, torch.eye(4))
    assert torch.equal(
        options.tool_calibrations[0].contact_frame_to_eef,
        torch.eye(4),
    )
    assert options._contact_distance_for("alternate_arm") == pytest.approx(0.08)
    assert options._contact_distance_for("arm") == pytest.approx(0.03)


def _door_affordance(*, opening_direction: int = 1) -> OpenDoorAffordance:
    """Build a handle at local +X around a local +Z hinge for pure tests."""
    return OpenDoorAffordance(
        mesh_vertices=torch.tensor(
            [
                [0.9, -0.1, 0.0],
                [1.1, -0.1, 0.0],
                [1.0, 0.2, 0.0],
            ]
        ),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        rotation_axis=torch.tensor([0.0, 0.0, 1.0]),
        axis_origin=(0.0, 0.0, 0.0),
        joint_name="door_hinge",
        joint_limits=(0.0, math.pi / 2),
        opening_direction=opening_direction,
    )


@pytest.mark.parametrize(
    ("sample_count", "hand_interp_steps", "door_waypoint_count"),
    [(24, 3, 4), (300, 30, 50)],
    ids=["compact", "microwave"],
)
@pytest.mark.parametrize("closing", [False, True])
def test_open_door_plans_approach_grasp_arc_release_and_rotated_retract(
    sample_count: int, hand_interp_steps: int, door_waypoint_count: int, closing: bool
) -> None:
    affordance = _door_affordance()
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    generator = _motion_generator()
    action = _bind_action(generator, OpenDoor())
    grasp_calls: list[torch.Tensor] = []

    def sample_grasp(
        *,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
        **_: object,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        grasp_calls.append(approach_direction)
        grasp_pose = obj_poses.clone()
        grasp_pose[:, 0, 3] = 1.0
        return [
            (grasp_pose[index : index + 1], torch.zeros(1)) for index in range(NUM_ENVS)
        ]

    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(side_effect=sample_grasp)
    options = OpenDoorOptions(
        hand_interp_steps=hand_interp_steps,
        door_waypoint_count=door_waypoint_count,
        approach_distance=0.1,
        retract_distance=0.1,
    )
    link_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(
                semantics,
                SceneEntityPose("target"),
                open_fraction=1.0 / 3.0,
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=sample_count),
            skill_options=options,
        ),
        _context(
            scene=_door_scene(
                link_pose,
                hinge_position=torch.full(
                    (NUM_ENVS, 1), math.pi / 2 if closing else 0.0
                ),
            )
        ),
    )

    trajectory = _joint_trajectory(plan)
    assert plan.plan_success.tolist() == [True, True]
    assert plan.scene_dependencies == ("target",)
    assert plan.scene_dependency_end_segment == "reach"
    assert trajectory.positions.shape == (NUM_ENVS, sample_count, ROBOT_DOF)
    assert [segment.name for segment in plan.segments] == [
        "approach",
        "reach",
        "close",
        "open",
        "release",
        "retract",
    ]
    assert torch.all(
        trajectory.positions[:, plan.segment("close").stop - 1, ARM_DOF:] == 1.0
    )
    assert torch.all(
        trajectory.positions[:, plan.segment("release").stop - 1, ARM_DOF:] == 0.0
    )
    assert torch.allclose(
        grasp_calls[0],
        torch.tensor([0.0, -1.0, 0.0]).expand(NUM_ENVS, -1),
        atol=1.0e-6,
    )
    planned_targets = _cartesian_targets(generator)
    assert torch.allclose(
        planned_targets[0][:, :3, 3],
        torch.tensor([1.0, 0.0, -0.1]).expand(NUM_ENVS, -1),
        atol=1.0e-6,
    )
    angle = -math.pi / 3 if closing else math.pi / 6
    expected_retract = torch.tensor(
        [
            math.cos(angle) - options.retract_distance * math.sin(angle),
            math.sin(angle) + options.retract_distance * math.cos(angle),
            0.0,
        ]
    )
    assert torch.allclose(
        planned_targets[-1][:, :3, 3],
        expected_retract.expand(NUM_ENVS, -1),
        atol=1.0e-6,
    )


def test_open_door_screens_link_local_grasps_without_free_object_labels() -> None:
    from embodichain.lab.sim.atomic_skills import prepare_grasp_request

    motion = _motion_generator()
    action = _bind_action(motion, OpenDoor())
    local = torch.eye(4).repeat(2, 1, 1)
    local[:, 0, 3] = torch.tensor([2.0, 1.0])
    options = OpenDoorOptions(handle_grasp_poses=local, hand_interp_steps=3)
    local.zero_()
    link = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    link[1, 2, 3] = 0.25
    context = _context(scene=_door_scene(link))
    request = action.resolve_request(
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(
                ObjectSemantics(
                    affordance=_door_affordance(), geometry={}, entity_id=DOOR_ENTITY_ID
                ),
                SceneEntityPose("target"),
                open_fraction=1 / 3,
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=60),
            skill_options=options,
        )
    )
    assert prepare_grasp_request(request, {}, context, require_all_hands=True) == {}
    original = motion.robot.compute_batch_ik.side_effect

    def ik(pose, **kwargs):
        valid, joints = original(pose, **kwargs)
        # At 30 degrees only the longer grasp in the first arena exceeds reach.
        valid[0] &= pose[0, :, 1, 3] < 0.8
        return valid, joints

    motion.robot.compute_batch_ik.side_effect = ik
    plan = action.plan(request, context)
    assert plan.plan_success.all()
    torch.testing.assert_close(
        _cartesian_targets(motion)[0][:, :3, 3],
        torch.tensor([[1.0, 0.0, -0.1], [2.0, 0.0, 0.15]]),
    )
    with pytest.raises(ValueError, match="handle_grasp_poses"):
        OpenDoorOptions(handle_grasp_poses=torch.empty(0, 4, 4))
    with pytest.raises(ValueError, match="handle_grasp_poses"):
        OpenDoorOptions(handle_grasp_poses=torch.zeros(1, 4, 4))


def test_open_door_approach_seeds_keep_the_most_continuous_contact_path() -> None:
    semantics = ObjectSemantics(
        affordance=_door_affordance(),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    generator = _motion_generator()
    robot = generator.robot
    action = _bind_action(generator, OpenDoor())
    grasp_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    grasp_pose[:, 0, 3] = 1.0
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (grasp_pose[index : index + 1], torch.zeros(1)) for index in range(NUM_ENVS)
        ]
    )
    limits = torch.tensor([-3.0, 3.0]).expand(NUM_ENVS, ARM_DOF, 2).clone()
    robot.get_qpos_limits.return_value = limits
    planned_batch_ik = robot.compute_batch_ik.side_effect
    continuous_calls: list[tuple[int, torch.Tensor]] = []

    def compute_batch_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        continuous: bool = False,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not continuous:
            return planned_batch_ik(pose=pose, name=name, joint_seed=joint_seed)
        continuous_calls.append((pose.shape[1], joint_seed.clone()))
        path = joint_seed[:, None].expand(-1, pose.shape[1], -1).clone()
        if pose.shape[1] > 1:
            # Row 0 jumps branches mid-path unless its last joint starts at -1;
            # row 1 is smooth from every posture.
            jump = (joint_seed[0, -1] - -1.0).abs() > 1.0e-6
            path[0, pose.shape[1] // 2 :, 0] += 1.0 if bool(jump) else 0.0
        return torch.ones(path.shape[:2], dtype=torch.bool), path

    robot.compute_batch_ik.side_effect = compute_batch_ik
    options = OpenDoorOptions(hand_interp_steps=3, door_waypoint_count=4)
    seeded = replace(options, approach_ik_seeds=2)
    invocation = SkillInvocation(
        skill_id="open_door",
        goal=OpenDoorGoal(semantics, SceneEntityPose("target"), open_fraction=0.5),
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=seeded,
    )

    plan = _plan_action(action, invocation, _context(scene=_door_scene()))

    assert plan.plan_success.tolist() == [True, True]
    approach_end = _joint_trajectory(plan).positions[
        :, plan.segment("approach").stop - 1, :ARM_DOF
    ]
    # Seeds hold the last joint at -1 and 1 inside its limits. Row 0 takes the
    # only posture with a continuous path; row 1 keeps the start-state posture.
    assert approach_end[:, -1].tolist() == pytest.approx([-1.0, 0.0])
    n_reach, n_open, n_retract = OpenDoor._motion_segment_lengths(24, 3, 4)[1:]
    path_length = 4 * (n_reach + n_open + n_retract) - 3
    assert [count for count, _ in continuous_calls] == [1, path_length] * 3
    with pytest.raises(ValueError, match="approach_ik_seeds"):
        OpenDoorOptions(approach_ik_seeds=-1)
    with pytest.raises(ValueError, match="approach_ik_seeds"):
        OpenDoorOptions(approach_ik_seeds=True)


@pytest.mark.parametrize("paired", [False, True])
def test_open_door_checks_ranked_handle_labels_against_hinge_path(paired: bool) -> None:
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    motion = _motion_generator()
    action = _bind_action(motion, OpenDoor())
    service = _GRASP_GENERATORS[id(action)]
    poses = torch.eye(4).repeat(51, 1, 1)
    poses[:, :3, :3] = _requested_grasp_rotations(torch.tensor([0.0, -1.0, 0.0]))
    poses[:50, 0, 3] = 2.0
    poses[-1, 0, 3] = 1.0
    order = torch.arange(len(poses)).expand(NUM_ENVS, -1)
    if paired:
        # Only the reachable label has a second physically tested orientation.
        mirrored = poses[-1:].clone()
        mirrored[:, :3, :2] *= -1
        poses = torch.cat((poses, mirrored))
        order = torch.stack((order, torch.full_like(order, -1)), dim=-1)
        order[:, -1, 1] = 51
        starts = poses[50:51].repeat(NUM_ENVS, 1, 1)
        starts[1, :3, :2] *= -1
        motion.robot.compute_fk.side_effect = None
        motion.robot.compute_fk.return_value = starts
    else:
        # The external provider's first label is reachable but points away.
        poses[0] = torch.eye(4)
        poses[0, 0, 3] = 1.0
    service.validated_labels = Mock(
        spec=ValidatedGraspCache if paired else None,
        return_value=(poses, order, "handle"),
    )
    original = motion.robot.compute_batch_ik.side_effect

    def ik(pose, **kwargs):
        valid, joints = original(pose, **kwargs)
        # Only during hinge rotation does the first group exceed the Y limit.
        return valid & (pose[..., 1, 3] < 0.8), joints

    motion.robot.compute_batch_ik.side_effect = ik
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(
                ObjectSemantics(
                    affordance=_door_affordance(), geometry={}, entity_id=DOOR_ENTITY_ID
                ),
                SceneEntityPose("target"),
                open_fraction=1 / 3,
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=60),
            skill_options=OpenDoorOptions(hand_interp_steps=3),
        ),
        _context(scene=_door_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1))),
    )
    assert service.validated_labels.call_args.kwargs["on_support"] is False
    if paired:
        assert service.validated_labels.call_args.kwargs["group_variants"] is True
    assert plan.plan_success.all()
    assert plan.diagnostics.metadata["affordance_sample"]["grasp"]["candidate_ids"] == [
        50,
        51 if paired else 50,
    ]


def test_open_door_gives_a_label_whose_motion_fails_way_to_the_next() -> None:
    """The IK screen accepts both labels; the planned arc of the best one fails."""
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    action = _bind_action(_motion_generator(), OpenDoor())
    service = _GRASP_GENERATORS[id(action)]
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[:, 0, 3] = torch.tensor([1.0, 1.1])
    service.validated_labels = Mock(
        spec=ValidatedGraspCache,
        return_value=(poses, torch.arange(2).expand(NUM_ENVS, -1), "handle"),
    )
    native = action._plan_grasp_trajectory
    planned = []

    def plan_grasp_trajectory(request, context, grasp_xpos, *args):
        success, full, lengths = native(request, context, grasp_xpos, *args)
        planned.append(grasp_xpos[:, 0, 3].tolist())
        # As a wrist joint reaching its limit along the arc would.
        return success & (grasp_xpos[:, 0, 3] > 1.05), full, lengths

    action._plan_grasp_trajectory = plan_grasp_trajectory
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(
                ObjectSemantics(
                    affordance=_door_affordance(), geometry={}, entity_id=DOOR_ENTITY_ID
                ),
                SceneEntityPose("target"),
                open_fraction=1 / 3,
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=60),
            skill_options=OpenDoorOptions(hand_interp_steps=3),
        ),
        _context(scene=_door_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1))),
    )

    assert plan.plan_success.all()
    grasp = plan.diagnostics.metadata["affordance_sample"]["grasp"]
    assert grasp["candidate_ids"] == [1] * NUM_ENVS
    # The selection planned the best label, then the next; the plan reuses it.
    assert planned == [[1.0] * NUM_ENVS, pytest.approx([1.1] * NUM_ENVS)]


@pytest.mark.parametrize("left_out_label", [1.0, 1.1], ids=["failed", "chosen"])
def test_open_door_notes_only_what_the_plan_of_its_chosen_label_left_out(
    left_out_label: float,
) -> None:
    """A label whose arc fails takes the obstacles its plan left out along."""
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache
    from embodichain.lab.sim.motion._left_out_obstacles import (
        _note_left_out_obstacles,
    )

    action = _bind_action(_motion_generator(), OpenDoor())
    service = _GRASP_GENERATORS[id(action)]
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[:, 0, 3] = torch.tensor([1.0, 1.1])
    service.validated_labels = Mock(
        spec=ValidatedGraspCache,
        return_value=(poses, torch.arange(2).expand(NUM_ENVS, -1), "handle"),
    )
    native = action._plan_grasp_trajectory
    planned = []

    def plan_grasp_trajectory(request, context, grasp_xpos, *args):
        planned.append(grasp_xpos[:, 0, 3].tolist())
        if torch.allclose(grasp_xpos[:, 0, 3], torch.tensor(left_out_label)):
            # The approach was planned again without the pot.
            _note_left_out_obstacles(("pot",))
        success, full, lengths = native(request, context, grasp_xpos, *args)
        # As a wrist joint reaching its limit along the arc would.
        return success & (grasp_xpos[:, 0, 3] > 1.05), full, lengths

    action._plan_grasp_trajectory = plan_grasp_trajectory
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(
                ObjectSemantics(
                    affordance=_door_affordance(), geometry={}, entity_id=DOOR_ENTITY_ID
                ),
                SceneEntityPose("target"),
                open_fraction=1 / 3,
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=60),
            skill_options=OpenDoorOptions(hand_interp_steps=3),
        ),
        _context(scene=_door_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1))),
    )

    assert plan.plan_success.all()
    # The plan reuses the selection's plan of the next label, record included.
    assert planned == [[1.0] * NUM_ENVS, pytest.approx([1.1] * NUM_ENVS)]
    assert ("pot" in plan.collision_ignored_entities) is (left_out_label == 1.1)


def test_grasp_retry_notes_only_what_the_plans_it_keeps_left_out() -> None:
    """Rows restored on their other side keep that plan's record, not the first one's."""
    from embodichain.lab.sim.atomic_skills._grasp_selection import (
        _PairedGraspSample,
        plan_grasp_motion,
    )
    from embodichain.lab.sim.motion._left_out_obstacles import (
        _collect_left_out_obstacles,
        _note_left_out_obstacles,
    )

    other_side = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    other_side[:, 1, 3] = 0.2
    sample = _PairedGraspSample(
        success=torch.tensor([True, True]),
        poses=torch.eye(4).repeat(NUM_ENVS, 1, 1),
        metadata={"candidate_ids": [3, 4], "candidate_sides": [0, 0]},
        alternate_ids=torch.tensor([5, 6]),
        alternate_poses=other_side,
    )

    def plan_motion(poses):
        other = bool((poses[:, 1, 3] > 0.1).all())
        # Both plans fell back; only the other side's motion then succeeds.
        _note_left_out_obstacles(("cup",) if other else ("pot",))
        motion = {"approach": torch.full((NUM_ENVS, 3, ARM_DOF), float(other))}
        return torch.full((NUM_ENVS,), other), motion

    with _collect_left_out_obstacles() as left_out:
        adopted, success, motion = plan_grasp_motion(sample, plan_motion)

    assert success.tolist() == [True, True]
    assert adopted.poses[:, 1, 3].tolist() == pytest.approx([0.2, 0.2])
    assert bool((motion["approach"] == 1.0).all())
    assert left_out == {"cup"}
    with _collect_left_out_obstacles() as partial:
        _note_left_out_obstacles(("cup",), torch.tensor([True, False]))
    assert not partial


@pytest.mark.parametrize(
    ("skill", "host_rows"),
    [
        ("slide", None),
        ("open_door", None),
        ("pick_up", None),
        ("pick_up", (0, 1)),
        ("pick_up", (1,)),
    ],
)
def test_paired_grasps_retry_an_interior_ik_failure_on_the_other_side(
    skill: str,
    host_rows: tuple[int, ...] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse waypoint IK accepts both sides; row zero cannot traverse the mirrored path."""
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    generator = _motion_generator()
    link = torch.eye(4).expand(NUM_ENVS, -1, -1)
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[:, 0, 3] = 1
    poses[1, :3, :2] *= -1
    wrist = poses[1].expand(NUM_ENVS, -1, -1).clone()
    generator.robot.compute_fk.side_effect = None
    generator.robot.compute_fk.return_value = wrist
    door = _door_affordance()
    context = _context()
    if skill == "open_door":
        action = _bind_action(generator, OpenDoor())
        goal = OpenDoorGoal(
            ObjectSemantics(affordance=door, geometry={}, entity_id=DOOR_ENTITY_ID),
            SceneEntityPose("target"),
            open_fraction=1 / 3,
        )
        options = OpenDoorOptions(approach_distance=0.1, hand_interp_steps=3)
        context = _context(scene=_door_scene(link))
    elif skill == "slide":
        action = _bind_action(generator, Slide())
        affordance = SlideAffordance(
            mesh_vertices=door.mesh_vertices,
            mesh_triangles=door.mesh_triangles,
            translation_axis=torch.tensor([0.0, -1.0, 0.0]),
        )
        goal = SlideGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"),
            link,
        )
        options = SlideOptions(
            approach_distance=0.1,
            translation_distance=0.2,
            direction="pull",
            hand_interp_steps=3,
        )
    else:
        action = _bind_action(generator, PickUp())
        affordance = AntipodalAffordance(
            mesh_vertices=door.mesh_vertices, mesh_triangles=door.mesh_triangles
        )
        goal = GraspGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"),
            object_pose=link,
        )
        options = PickUpOptions(
            approach_direction=torch.tensor([0.0, 0.0, 1.0]),
            cartesian_lift=True,
            lift_height=0.1,
            hand_interp_steps=3,
        )
    service = _GRASP_GENERATORS[id(action)]
    service.validated_labels = Mock(
        spec=ValidatedGraspCache,
        return_value=(
            poses,
            torch.tensor([[[0, 1]]]).expand(NUM_ENVS, -1, -1),
            "physical",
        ),
    )
    failed_waypoints = []

    def ik(pose, joint_seed, **kwargs):
        height_or_reach = pose[:, 2 if skill == "pick_up" else 1, 3]
        interior = (height_or_reach > 0.02) & (height_or_reach < 0.085)
        blocked = interior & (pose[:, 0, 0] < -0.9) & (pose[:, 0, 3] > 0.99)
        blocked[1] = False
        if blocked[0]:
            failed_waypoints.append(height_or_reach[0].item())
        return ~blocked, joint_seed.clone()

    generator.robot.compute_ik.side_effect = ik
    checked_rows = []
    accepted_trajectory = []
    if host_rows is not None:

        def check_approach(env_ids, commands):
            checked_rows.append(env_ids.tolist())
            return torch.ones(len(env_ids), dtype=torch.bool)

        context = replace(
            context,
            planning_mask=torch.tensor([row in host_rows for row in range(NUM_ENVS)]),
            affordance_sampling=AffordanceSamplingContext(
                check_grasp_approach=check_approach
            ),
        )
        native = action._get_full_pickup_trajectory

        def plan_sample(*args, **kwargs):
            success, full, lengths = native(*args, **kwargs)
            if not accepted_trajectory:
                accepted_trajectory.append(full[1].clone())
            else:
                # A fresh solve for row zero can invalidate row one's previously checked command.
                success[1] = False
                full[1] += 1
                full = torch.cat((full, full[:, -1:]), dim=1)
                lengths["lift"] += 1
            return success, full, lengths

        planned = Mock(side_effect=plan_sample)
        monkeypatch.setattr(action, "_get_full_pickup_trajectory", planned)
    invocation = SkillInvocation(
        skill_id=skill,
        goal=goal,
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=60),
        skill_options=options,
    )
    plan = _plan_action(action, invocation, context)
    assert failed_waypoints
    retry_row_zero = host_rows != (1,)
    assert plan.plan_success.tolist() == [retry_row_zero, True]
    grasp = plan.diagnostics.metadata["affordance_sample"]["grasp"]
    sides = [0, 1] if retry_row_zero else [1, 1]
    assert grasp["candidate_ids"] == sides
    assert grasp["candidate_sides"] == sides
    torch.testing.assert_close(torch.tensor(grasp["selected_poses"]), poses[sides])
    if host_rows is not None:
        assert planned.call_count == (2 if retry_row_zero else 1)
        assert checked_rows == ([[1], [0]] if retry_row_zero else [[1]])
        first = accepted_trajectory[0]
        torch.testing.assert_close(
            _joint_trajectory(plan).positions[1],
            torch.cat((first, first[-1:])) if retry_row_zero else first,
        )


def test_open_door_interpolates_link_arc_and_recovers_eef_poses() -> None:
    action = _bind_action(_motion_generator(), OpenDoor())
    link_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    grasp_pose = link_pose.clone()
    grasp_pose[:, 0, 3] = 1.0

    opened_links, opened_eef = action._opened_link_and_eef_poses(
        link_pose,
        grasp_pose,
        torch.tensor([0.0, 0.0, 1.0]),
        (0.0, 0.0, 0.0),
        torch.tensor([math.pi / 6, math.pi / 4]),
        4,
    )

    expected_positions = torch.tensor(
        [
            [math.cos(math.pi / 6), math.sin(math.pi / 6), 0.0],
            [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0],
        ]
    )
    assert opened_links.shape == (NUM_ENVS, 4, 4, 4)
    assert torch.allclose(
        opened_eef[:, -1, :3, 3],
        expected_positions,
        atol=1.0e-6,
    )


@pytest.mark.parametrize(
    ("direction", "fraction", "positions", "expected"),
    [
        (-1, 0.5, [math.pi / 2, 0.0], [-math.pi / 4, math.pi / 4]),
        (1, 0.0, [math.pi / 2, math.pi / 4], [-math.pi / 2, -math.pi / 4]),
        (-1, 0.0, [0.0, math.pi / 4], [math.pi / 2, math.pi / 4]),
    ],
)
def test_open_door_resolves_absolute_target_in_either_direction(
    direction: int, fraction: float, positions: list[float], expected: list[float]
) -> None:
    action = _bind_action(_motion_generator(), OpenDoor())
    rotation, active, reached, valid = action._resolve_hinge_rotation(
        fraction,
        torch.tensor(positions)[:, None],
        None,
        (0.0, math.pi / 2),
        direction,
        _context(),
        tolerance=1.0e-4,
    )
    assert torch.allclose(rotation, torch.tensor(expected))
    assert active.tolist() == [True, True]
    assert reached.tolist() == [False, False]
    assert valid.tolist() == [True, True]


def test_open_door_reads_a_hinge_resting_just_past_its_limit_as_the_limit() -> None:
    action = _bind_action(_motion_generator(), OpenDoor())
    # A lid pressed onto its closed stop reads 0.008 rad below the lower
    # limit in one row; the other is far outside the joint range.
    rotation, active, _, valid = action._resolve_hinge_rotation(
        1.0,
        torch.tensor([[-0.168], [-0.5]]),
        None,
        (-0.16, 2.1),
        1,
        _context(),
        tolerance=1.0e-4,
    )

    assert valid.tolist() == [True, False]
    assert active.tolist() == [True, False]
    assert rotation[0].item() == pytest.approx(2.26)


@pytest.mark.parametrize(
    "positions,valid_mask",
    [
        ([float("nan"), 0.0], [True, False]),
        ([0.0, math.pi / 2], [False, False]),
    ],
)
def test_open_door_rejects_invalid_observations(
    positions: list[float], valid_mask: list[bool]
) -> None:
    action = _bind_action(_motion_generator(), OpenDoor())
    rotation, active, reached, valid = action._resolve_hinge_rotation(
        0.5,
        torch.tensor(positions)[:, None],
        torch.tensor(valid_mask),
        (0.0, math.pi / 2),
        1,
        _context(),
        tolerance=1.0e-4,
    )
    assert rotation.tolist() == [0.0, 0.0]
    assert not (active | reached | valid).any()


def test_open_door_holds_failed_grasp_environment() -> None:
    semantics = ObjectSemantics(
        affordance=_door_affordance(),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    generator = _motion_generator()
    action = _bind_action(generator, OpenDoor())
    grasp_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    grasp_pose[:, 0, 3] = 1.0
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (grasp_pose[0:1], torch.zeros(1)),
            (torch.empty(0, 4, 4), torch.empty(0)),
        ]
    )
    context = _context()

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(semantics, torch.eye(4), open_fraction=0.5),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=18),
            skill_options=OpenDoorOptions(
                hand_interp_steps=3,
                door_waypoint_count=4,
            ),
        ),
        replace(context, scene=_door_scene()),
    )

    assert plan.plan_success.tolist() == [True, False]
    trajectory = _joint_trajectory(plan)
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).expand(18, -1),
    )


@pytest.mark.parametrize("action_kind", ["open_door", "twist"])
def test_exact_contact_path_holds_row_after_partial_ik_failure(
    action_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _motion_generator()

    def position_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del name
        qpos = joint_seed.clone()
        qpos[:, :3] = pose[:, :3, 3]
        return torch.tensor([True, False]), qpos

    def position_fk(
        qpos: torch.Tensor,
        name: str,
        to_matrix: bool,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del name, to_matrix
        pose = torch.eye(4).repeat(qpos.shape[0], 1, 1)
        pose[:, :3, 3] = qpos[:, :3]
        return pose

    def validate_exact_start(
        self: MotionGenerator,
        target_poses: torch.Tensor,
        solved_keyframes: torch.Tensor,
        options,
        row_success: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del target_poses, row_success
        if options.cartesian_path_sampler is not None:
            sampled = options.cartesian_path_sampler(torch.tensor([0.0, 1.0]))
            start_pose = self.robot.compute_fk(
                qpos=solved_keyframes[:, 0],
                name=options.control_part,
                to_matrix=True,
            )
            if not torch.allclose(sampled[:, 0], start_pose, atol=1.0e-6):
                raise ValueError("cartesian_path_sampler start differs from FK")
        return (
            torch.ones(solved_keyframes.shape[0], dtype=torch.bool),
            solved_keyframes,
        )

    generator.robot.compute_ik.side_effect = position_ik
    generator.robot.compute_fk.side_effect = position_fk
    monkeypatch.setattr(
        MotionGenerator,
        "_interpolate_cartesian_with_limits",
        validate_exact_start,
    )
    if action_kind == "open_door":
        action = _bind_action(generator, OpenDoor())
        grasp_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
        grasp_pose[:, 0, 3] = 1.0
        _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
            return_value=[
                (grasp_pose[index : index + 1], torch.zeros(1))
                for index in range(NUM_ENVS)
            ]
        )
        semantics = ObjectSemantics(
            affordance=_door_affordance(),
            geometry={},
            entity_id=DOOR_ENTITY_ID,
        )
        goal = OpenDoorGoal(semantics, torch.eye(4), open_fraction=0.5)
        options = OpenDoorOptions(hand_interp_steps=3, door_waypoint_count=4)
        context = _context(scene=_door_scene())
    else:
        action = _bind_action(generator, Twist())
        semantics = ObjectSemantics(
            affordance=TwistAffordance(
                grasp_position=(0.0, 0.0, 0.0),
                axis_origin=(0.0, 0.0, 0.0),
                twist_axis=torch.tensor([0.0, 0.0, 1.0]),
            ),
            geometry={},
            entity_id="knob",
        )
        goal = TwistGoal(semantics, torch.eye(4))
        options = TwistOptions(hand_interp_steps=3, twist_waypoint_count=4)
        context = _context()

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=goal,
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=options,
        ),
        context,
    )

    assert plan.plan_success.tolist() == [True, False]
    trajectory = _joint_trajectory(plan)
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).expand_as(trajectory.positions[1]),
    )


@pytest.mark.parametrize("opening_direction", [1, -1])
def test_open_door_accepts_mixed_opening_and_closing_rows(
    opening_direction: int,
) -> None:
    semantics = ObjectSemantics(
        affordance=_door_affordance(opening_direction=opening_direction),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    action = _bind_action(_motion_generator(), OpenDoor())
    context = _context(
        scene=_door_scene(
            hinge_position=torch.tensor([[0.0], [math.pi / 2]]),
        )
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(
                semantics,
                SceneEntityPose("target"),
                open_fraction=torch.tensor([0.5, 0.25]),
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=OpenDoorOptions(
                hand_interp_steps=3,
                door_waypoint_count=4,
            ),
        ),
        context,
    )

    assert plan.plan_success.tolist() == [True, True]
    trajectory = _joint_trajectory(plan)
    assert torch.all(
        trajectory.positions[:, plan.segment("close").stop - 1, ARM_DOF:] == 1.0
    )
    assert torch.all(
        trajectory.positions[:, plan.segment("release").stop - 1, ARM_DOF:] == 0.0
    )
    # Planning leaves the measured hinge and robot state untouched.
    assert context.scene.articulation_joints[
        (DOOR_ENTITY_ID, "door_hinge")
    ].position.tolist() == [[0.0], [pytest.approx(math.pi / 2)]]


def test_open_door_fails_rows_with_invalid_fraction_or_out_of_limit_hinge() -> None:
    semantics = ObjectSemantics(
        affordance=_door_affordance(),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    action = _bind_action(_motion_generator(), OpenDoor())
    context = _context(
        scene=_door_scene(
            hinge_position=torch.tensor([[0.0], [math.pi]]),
        )
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(
                semantics,
                SceneEntityPose("target"),
                open_fraction=torch.tensor([1.1, 0.5]),
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=OpenDoorOptions(
                hand_interp_steps=3,
                door_waypoint_count=4,
            ),
        ),
        context,
    )

    assert plan.plan_success.tolist() == [False, False]
    assert "invalid" in plan.diagnostics.messages[0]


def test_open_door_holds_row_already_at_requested_open_fraction() -> None:
    semantics = ObjectSemantics(
        affordance=_door_affordance(),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    action = _bind_action(_motion_generator(), OpenDoor())
    context = _context(
        scene=_door_scene(
            hinge_position=torch.tensor([[math.pi / 4], [0.0]]),
        )
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(
                semantics,
                SceneEntityPose("target"),
                open_fraction=0.5,
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=OpenDoorOptions(
                hand_interp_steps=3,
                door_waypoint_count=4,
            ),
        ),
        context,
    )

    assert plan.plan_success.tolist() == [True, True]
    assert torch.allclose(
        _joint_trajectory(plan).positions[0],
        context.robot.qpos[0]
        .unsqueeze(0)
        .expand(_joint_trajectory(plan).waypoint_count, -1),
    )


def test_open_door_fails_when_live_hinge_observation_is_missing() -> None:
    semantics = ObjectSemantics(
        affordance=_door_affordance(),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    action = _bind_action(_motion_generator(), OpenDoor())

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="open_door",
            goal=OpenDoorGoal(semantics, torch.eye(4), open_fraction=0.5),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=OpenDoorOptions(
                hand_interp_steps=3,
                door_waypoint_count=4,
            ),
        ),
        _context(),
    )

    assert plan.plan_success.tolist() == [False, False]
    assert plan.diagnostics.messages == (
        "No observed articulation joint named 'door_hinge'.",
    )


def test_open_door_rejects_wrong_affordance_and_invalid_goal_shape() -> None:
    action = _bind_action(_motion_generator(), OpenDoor())
    semantics = ObjectSemantics(
        affordance=Affordance(),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="handle",
    )

    with pytest.raises(ValueError, match="OpenDoorAffordance"):
        _plan_action(
            action,
            _invocation(
                action,
                OpenDoorGoal(semantics, torch.eye(4), open_fraction=0.5),
            ),
            _context(),
        )
    with pytest.raises(ValueError, match="scalar or have shape"):
        OpenDoorGoal(
            semantics,
            torch.eye(4),
            open_fraction=torch.zeros(2, 1),
        )


def test_open_door_validates_goal_binding_owner_and_endpoint_coverage() -> None:
    action = _bind_action(_motion_generator(), OpenDoor())
    semantics = ObjectSemantics(
        affordance=_door_affordance(),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    valid_goal = OpenDoorGoal(semantics, torch.eye(4), open_fraction=0.5)

    with pytest.raises(TypeError, match="expects goal OpenDoorGoal"):
        action.resolve_request(
            SkillInvocation(
                skill_id="open_door",
                goal=object(),
                binding=_binding(action),
            )
        )
    with pytest.raises(ValueError, match="another engine instance"):
        action.resolve_request(
            SkillInvocation(
                skill_id="open_door",
                goal=valid_goal,
                binding=replace(_binding(action), owner_id="another-engine"),
            )
        )
    with pytest.raises(ValueError, match="missing=.*grasp"):
        action.resolve_request(
            SkillInvocation(
                skill_id="open_door",
                goal=valid_goal,
                binding=SkillBinding(
                    owner_id=_ACTION_ENGINES[id(action)].binding_owner_id,
                ),
            )
        )


@pytest.mark.parametrize(
    ("sample_count", "hand_interp_steps"),
    [(24, 3), (256, 12)],
    ids=["compact", "microwave"],
)
def test_press_plans_close_approach_press_and_retract(
    sample_count: int, hand_interp_steps: int
) -> None:
    affordance = PressAffordance(
        press_axis=torch.tensor([1.0, 0.0, 0.0]),
        press_position=(0.0, 0.0, 0.0),
    )
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="button",
        entity_id="button",
    )
    generator = _motion_generator()
    action = _bind_action(generator, Press())
    options = PressOptions(
        hand_interp_steps=hand_interp_steps,
        approach_distance=0.1,
        press_distance=0.02,
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="press",
            goal=PressGoal(semantics, torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=sample_count),
            skill_options=options,
        ),
        _context(),
    )

    assert plan.plan_success.tolist() == [True, True]
    trajectory = _joint_trajectory(plan)
    assert trajectory.positions.shape == (NUM_ENVS, sample_count, ROBOT_DOF)
    assert [segment.name for segment in plan.segments] == [
        "close",
        "approach",
        "contact",
        "press",
        "retract",
    ]
    assert torch.all(
        trajectory.positions[:, plan.segment("close").stop - 1, ARM_DOF:] == 1.0
    )
    contact_pose = affordance.get_press_pose(torch.eye(4).repeat(NUM_ENVS, 1, 1))
    expected_approach = (
        contact_pose[:, :3, 3] - contact_pose[:, :3, 2] * options.approach_distance
    )
    expected_pressed = (
        contact_pose[:, :3, 3] + contact_pose[:, :3, 2] * options.press_distance
    )
    planned_targets = _cartesian_targets(generator)
    motion_lengths = Press._motion_segment_lengths(
        sample_count, options.hand_interp_steps
    )
    contact_stop = 1 + motion_lengths[1] - 1
    press_stop = contact_stop + motion_lengths[2] - 1
    assert torch.allclose(planned_targets[0][:, :3, 3], expected_approach)
    assert torch.allclose(
        planned_targets[contact_stop - 1][:, :3, 3], contact_pose[:, :3, 3]
    )
    assert torch.allclose(planned_targets[press_stop - 1][:, :3, 3], expected_pressed)
    assert torch.allclose(planned_targets[-1][:, :3, 3], expected_approach)


def test_press_goes_as_deep_as_the_part_gives_way() -> None:
    """A part's own stroke replaces the options' press distance."""
    with pytest.raises(ValueError, match="press_distance"):
        PressAffordance(press_distance=0.0)
    affordance = PressAffordance(
        press_axis=torch.tensor([1.0, 0.0, 0.0]),
        press_position=(0.0, 0.0, 0.0),
        press_distance=0.008,
    )
    generator = _motion_generator()
    action = _bind_action(generator, Press())
    options = PressOptions(hand_interp_steps=3, press_distance=0.02)

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="press",
            goal=PressGoal(
                ObjectSemantics(
                    affordance=affordance,
                    geometry={},
                    label="button",
                    entity_id="button",
                ),
                torch.eye(4),
            ),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=options,
        ),
        _context(),
    )

    assert plan.plan_success.tolist() == [True, True]
    contact_pose = affordance.get_press_pose(torch.eye(4).repeat(NUM_ENVS, 1, 1))
    motion_lengths = Press._motion_segment_lengths(24, options.hand_interp_steps)
    press_stop = motion_lengths[1] + motion_lengths[2] - 1
    assert torch.allclose(
        _cartesian_targets(generator)[press_stop - 1][:, :3, 3],
        contact_pose[:, :3, 3] + contact_pose[:, :3, 2] * 0.008,
    )


def test_press_motion_gen_rejects_uncertified_contact_path() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, Press())
    semantics = ObjectSemantics(
        affordance=PressAffordance(
            press_axis=torch.tensor([1.0, 0.0, 0.0]),
            press_position=(0.0, 0.0, 0.0),
        ),
        geometry={},
        label="button",
        entity_id="button",
    )

    with pytest.raises(ValueError, match="requires strategy='ik_interp'"):
        _plan_action(
            action,
            SkillInvocation(
                skill_id="press",
                goal=PressGoal(semantics, torch.eye(4)),
                binding=_binding(action),
                motion_policy=MotionPolicy(strategy="motion_gen", sample_count=80),
            ),
            _context(),
        )

    generator.planner.plan.assert_not_called()


def test_press_combined_split_accepts_stationary_single_sample() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, Press())
    path = torch.zeros(NUM_ENVS, 1, ARM_DOF)
    targets = torch.eye(4).repeat(NUM_ENVS, 3, 1, 1)
    counts = (2, 3, 4, 5)
    parts = action._split_motion_path(
        path, torch.zeros(NUM_ENVS, 1), targets, "arm", counts, CONTROL_DT
    )
    for (part, dt), count in zip(parts, counts):
        torch.testing.assert_close(part, path.expand(-1, count, -1))
        torch.testing.assert_close(
            dt[:, 1:], torch.full((NUM_ENVS, count - 1), CONTROL_DT)
        )


def test_press_split_retimes_different_row_boundaries() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, Press())
    native_count = 24
    path = torch.zeros(NUM_ENVS, native_count, ARM_DOF)
    path[:, :, 0] = torch.arange(native_count) * 0.01
    dt = torch.full(path.shape[:2], CONTROL_DT)
    dt[:, 0] = 0.0
    boundaries = ((0, 6, 12, 18, 23), (0, 7, 15, 21, 23))
    targets = torch.eye(4).repeat(NUM_ENVS, 3, 1, 1)
    for row, indices in enumerate(boundaries):
        targets[row, :, :3, 3] = path[row, list(indices[1:-1]), :3]

    def path_fk(*, qpos, name, to_matrix):
        poses = torch.eye(4).repeat(NUM_ENVS, native_count, 1, 1)
        poses[:, :, :3, 3] = qpos[:, :, :3]
        return poses

    generator.robot.compute_batch_fk.side_effect = path_fk
    phases = action._split_motion_path(
        path, dt, targets, "arm", (2, 2, 2, 2), CONTROL_DT
    )

    for phase_index, (positions, intervals) in enumerate(phases):
        for row, indices in enumerate(boundaries):
            start, stop = indices[phase_index : phase_index + 2]
            torch.testing.assert_close(positions[row, 0], path[row, start])
            terminal = stop - start
            holds = positions[row, terminal:]
            assert torch.equal(holds, path[row, stop].expand_as(holds))
            assert torch.count_nonzero(intervals[row, terminal + 1 :]) == 0


def test_press_retiming_preserves_backend_dwell_and_arrival_offset() -> None:
    path = torch.tensor([[[0.0], [1.0], [1.0], [2.0]]]).expand(NUM_ENVS, -1, -1)
    # The repeated pose must dwell for 0.8 s; row 1 also starts with a 0.2 s hold.
    dt = torch.tensor([[0.0, 0.2, 0.8, 0.2], [0.2, 0.2, 0.8, 0.2]])
    positions, intervals = Press._retime_motion_phase(path, dt, 4, 0.1)

    torch.testing.assert_close(intervals.sum(dim=1), torch.tensor([1.2, 1.4]))
    torch.testing.assert_close(positions[0, 2:11, 0], torch.ones(9))
    torch.testing.assert_close(positions[1, :3, 0], torch.zeros(3))
    torch.testing.assert_close(positions[1, 4:13, 0], torch.ones(9))
    torch.testing.assert_close(positions[:, -1, 0], torch.full((NUM_ENVS,), 2.0))


@pytest.mark.parametrize("mode", ["auto", "off"])
@pytest.mark.parametrize("dynamic_ids", [(), ("wall",), ("wall", "missing")])
def test_press_validation_requires_complete_poses_and_respects_off(
    mode: str, dynamic_ids: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = _motion_generator()
    generator.planner.supports_joint_trajectory_validation = True
    generator.planner.collision_world_info = CollisionWorldInfo(
        entity_ids=dynamic_ids,
        dynamic_entity_ids=dynamic_ids,
        batch_mode="per_env",
        supports_updates=True,
    )
    obstacle_poses = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    obstacle_poses[:, 0, 3] = torch.tensor([1.0, 2.0])
    unconfigured_poses = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    unconfigured_poses[:, 1, 3] = torch.tensor([3.0, 4.0])
    scene = SceneSnapshot(
        timestamp=0.0,
        version=1,
        entities={
            "wall": EntityState(obstacle_poses),
            "unconfigured": EntityState(unconfigured_poses),
        },
        collision_entity_ids=("wall", "unconfigured"),
    )

    def validate(trajectory, *, control_part, obstacle_poses):
        assert control_part == "arm"
        if dynamic_ids:
            assert tuple(obstacle_poses) == ("wall",)
            torch.testing.assert_close(obstacle_poses["wall"], obstacle_poses_expected)
        else:
            assert obstacle_poses is None
        return torch.ones(trajectory.shape[:2], dtype=torch.bool)

    if mode == "off":
        monkeypatch.setattr(
            SceneSnapshot,
            "collision_obstacle_poses",
            Mock(side_effect=AssertionError("OFF must not read scene obstacle poses")),
        )
    obstacle_poses_expected = obstacle_poses.clone()
    generator.planner.validate_joint_trajectory.side_effect = validate
    action = _bind_action(generator, Press())
    semantics = ObjectSemantics(
        affordance=PressAffordance(press_position=(0.0, 0.0, 0.0)),
        geometry={},
        label="button",
        entity_id="button",
    )
    invocation = SkillInvocation(
        skill_id="press",
        goal=PressGoal(semantics, torch.eye(4)),
        binding=_binding(action),
        motion_policy=MotionPolicy(
            strategy="ik_interp", sample_count=21, dynamic_collision_mode=mode
        ),
        skill_options=PressOptions(hand_interp_steps=3),
    )

    plan = _plan_action(action, invocation, _context(scene=scene))

    missing = (
        dynamic_ids
        if mode == "off"
        else tuple(entity_id for entity_id in dynamic_ids if entity_id != "wall")
    )
    if missing:
        assert plan.plan_success.tolist() == [False, False]
        generator.planner.validate_joint_trajectory.assert_not_called()
        assert all(entity_id in plan.diagnostics.messages[0] for entity_id in missing)
        for frame in plan.commands.frames:
            assert not frame.active_mask.any()
    else:
        assert plan.plan_success.tolist() == [True, True]
        generator.planner.validate_joint_trajectory.assert_called_once()


def test_press_plans_from_rigid_object_pose_snapshot_with_option_position() -> None:
    affordance = PressAffordance(
        press_axis=torch.tensor([1.0, 0.0, 0.0]),
        press_position=(0.5, 0.5, 0.5),
    )
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="rigid-button",
        entity_id="rigid-button",
    )
    generator = _motion_generator()
    action = _bind_action(generator, Press())

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="press",
            goal=PressGoal(semantics, torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=24),
            skill_options=PressOptions(
                hand_interp_steps=3,
                press_position=(0.1, 0.2, 0.3),
            ),
        ),
        _context(),
    )

    assert plan.plan_success.tolist() == [True, True]
    planned_approach = generator.robot.compute_ik.call_args_list[0].kwargs["pose"]
    assert torch.allclose(
        planned_approach[:, :3, 3],
        torch.tensor([0.0, 0.2, 0.3]).expand(NUM_ENVS, -1),
    )


@pytest.mark.parametrize(
    ("dwell_duration", "expected_steps", "control_dt"),
    [(0.0, 0, CONTROL_DT), (0.001, 1, 0.02), (0.05, 3, 0.02), (0.14, 7, 0.02)],
)
def test_press_fk_path_passes_contact_and_remains_on_press_axis(
    dwell_duration: float,
    expected_steps: int,
    control_dt: float,
) -> None:
    generator = _motion_generator()

    def position_ik(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qpos = joint_seed.clone()
        qpos[:, :3] = pose[:, :3, 3]
        return torch.ones(NUM_ENVS, dtype=torch.bool), qpos

    def position_fk(
        qpos: torch.Tensor,
        name: str,
        to_matrix: bool,
    ) -> torch.Tensor:
        pose = torch.eye(4).repeat(qpos.shape[0], 1, 1)
        pose[:, :3, 3] = qpos[:, :3]
        return pose

    generator.robot.compute_ik.side_effect = position_ik
    generator.robot.compute_fk.side_effect = position_fk
    semantics = ObjectSemantics(
        affordance=PressAffordance(
            press_axis=torch.tensor([1.0, 0.0, 0.0]),
            press_position=(0.0, 0.0, 0.0),
        ),
        geometry={},
        label="button",
        entity_id="button",
    )
    action = _bind_action(generator, Press())
    invocation = SkillInvocation(
        skill_id="press",
        goal=PressGoal(semantics, torch.eye(4)),
        binding=_binding(action),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=PressOptions(
            hand_interp_steps=3, press_distance=0.04, dwell_duration=dwell_duration
        ),
    )
    context = replace(_context(), control_dt=control_dt)
    plan = _plan_action(action, invocation, context)

    trajectory = _joint_trajectory(plan)
    contact_arm = trajectory.positions[:, plan.segment("contact").stop - 1, :ARM_DOF]
    contact_fk = position_fk(contact_arm, "arm", True)
    assert torch.allclose(contact_fk[:, :3, 3], torch.zeros(NUM_ENVS, 3))
    press_segment = plan.segment("press")
    press_arm = trajectory.positions[
        :, press_segment.start : press_segment.stop, :ARM_DOF
    ]
    press_fk = position_fk(press_arm.reshape(-1, ARM_DOF), "arm", True).reshape(
        NUM_ENVS, -1, 4, 4
    )
    positions = press_fk[:, :, :3, 3]
    axis = torch.tensor([1.0, 0.0, 0.0])
    orthogonal = positions - (positions * axis).sum(dim=-1, keepdim=True) * axis
    assert torch.allclose(orthogonal, torch.zeros_like(orthogonal), atol=1.0e-6)
    assert torch.allclose(positions[:, -1], torch.tensor([0.04, 0.0, 0.0]))

    assert all(
        previous.stop == current.start
        for previous, current in zip(plan.segments, plan.segments[1:])
    )
    assert plan.segments[-1].stop == plan.commands.frame_count
    if expected_steps:
        dwell = plan.segment("dwell")
        retract = plan.segment("retract")
        assert dwell.start == press_segment.stop
        assert dwell.stop == retract.start
        assert dwell.stop - dwell.start == expected_steps
        terminal = trajectory.positions[:, press_segment.stop - 1 : press_segment.stop]
        torch.testing.assert_close(
            trajectory.positions[:, dwell.start : dwell.stop],
            terminal.expand(-1, expected_steps, -1),
        )
        assert (
            torch.count_nonzero(trajectory.velocities[:, dwell.start : dwell.stop]) == 0
        )
        assert torch.all(
            trajectory.positions[:, dwell.start : dwell.stop, ARM_DOF:] == 1.0
        )
        for index in range(dwell.start, dwell.stop):
            assert plan.segment_at(index).name == "dwell"
            frame = plan.commands.frames[index]
            torch.testing.assert_close(
                frame.hold_duration, torch.full((NUM_ENVS,), control_dt)
            )
            for command in frame.commands:
                assert torch.count_nonzero(command.payload.velocities) == 0
        # Compare to the zero-dwell public contract: only the terminal hold was
        # inserted; native motion samples/timing and the retreat stay identical.
        baseline = _plan_action(
            action,
            replace(
                invocation,
                skill_options=replace(invocation.skill_options, dwell_duration=0.0),
            ),
            context,
        )
        baseline_trajectory = _joint_trajectory(baseline)
        torch.testing.assert_close(
            torch.cat(
                (
                    trajectory.positions[:, : dwell.start],
                    trajectory.positions[:, dwell.stop :],
                ),
                dim=1,
            ),
            baseline_trajectory.positions,
        )
        torch.testing.assert_close(
            trajectory.duration - baseline_trajectory.duration,
            torch.full((NUM_ENVS,), expected_steps * control_dt),
        )
        torch.testing.assert_close(
            trajectory.dt[:, dwell.start : dwell.stop].sum(dim=1),
            torch.full((NUM_ENVS,), expected_steps * control_dt),
        )
    else:
        assert "dwell" not in [segment.name for segment in plan.segments]


def test_press_preserves_failed_environment_at_observed_qpos() -> None:
    semantics = ObjectSemantics(
        affordance=PressAffordance(
            press_axis=torch.tensor([1.0, 0.0, 0.0]),
            press_position=(0.0, 0.0, 0.0),
        ),
        geometry={},
        label="button",
        entity_id="button",
    )
    generator = _motion_generator()

    def partial_ik(
        pose: torch.Tensor | None = None,
        name: str | None = None,
        joint_seed: torch.Tensor | None = None,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert joint_seed is not None
        return torch.tensor([True, False]), torch.ones_like(joint_seed)

    generator.robot.compute_ik.side_effect = partial_ik
    action = _bind_action(generator, Press())
    context = _context()

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="press",
            goal=PressGoal(semantics, torch.eye(4)),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=18),
            skill_options=PressOptions(hand_interp_steps=3),
        ),
        context,
    )

    assert plan.plan_success.tolist() == [True, False]
    trajectory = _joint_trajectory(plan)
    assert not torch.allclose(trajectory.positions[0], context.robot.qpos[0])
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).expand(18, -1),
    )


def test_press_rejects_non_press_affordance() -> None:
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(
            mesh_vertices=torch.zeros(8, 3),
            mesh_triangles=torch.zeros(4, 3, dtype=torch.long),
        ),
        geometry={},
        label="mesh-button",
        entity_id="mesh-button",
    )
    action = _bind_action(_motion_generator(), Press())

    with pytest.raises(ValueError, match="PressAffordance"):
        _plan_action(
            action,
            _invocation(action, PressGoal(semantics, torch.eye(4))),
            _context(),
        )


@pytest.mark.parametrize("duration", [-0.01, float("nan"), float("inf"), True, "0.1"])
def test_press_rejects_invalid_dwell_duration(duration: object) -> None:
    with pytest.raises((TypeError, ValueError), match="dwell_duration"):
        PressOptions(dwell_duration=duration)


def test_press_requires_primary_arm_and_end_effector_bindings() -> None:
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        label="button",
        entity_id="button",
    )
    action = _bind_action(_motion_generator(), Press())
    invocation = SkillInvocation(
        skill_id="press",
        goal=PressGoal(semantics, torch.eye(4)),
        binding=SkillBinding(
            owner_id=_ACTION_ENGINES[id(action)].binding_owner_id,
        ),
    )

    with pytest.raises(ValueError, match="missing=.*grasp"):
        action.resolve_request(invocation)


def test_press_axis_belongs_to_affordance_not_skill_options() -> None:
    assert "press_axis" not in PressOptions.__dataclass_fields__


@pytest.mark.parametrize(
    "press_position",
    ((0.0, 1.0), (0.0, 1.0, float("nan"))),
)
def test_press_options_reject_invalid_press_position(
    press_position: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="press_position"):
        PressOptions(press_position=press_position)  # type: ignore[arg-type]


def test_twist_rejects_non_twist_affordance() -> None:
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(
            mesh_vertices=torch.zeros(8, 3),
            mesh_triangles=torch.zeros(4, 3, dtype=torch.long),
        ),
        geometry={},
        label="mesh-knob",
        entity_id="mesh-knob",
    )
    action = _bind_action(_motion_generator(), Twist())

    with pytest.raises(ValueError, match="TwistAffordance"):
        _plan_action(
            action,
            _invocation(action, TwistGoal(semantics, torch.eye(4))),
            _context(),
        )


def test_twist_axis_belongs_to_affordance_not_skill_options() -> None:
    assert "twist_axis" not in TwistOptions.__dataclass_fields__
    assert "approach_direction" not in TwistOptions.__dataclass_fields__


def test_twist_options_reject_non_finite_pre_grasp_distance() -> None:
    with pytest.raises(ValueError, match="pre_grasp_distance must be finite"):
        TwistOptions(pre_grasp_distance=float("nan"))


def test_slide_rejects_non_slide_affordance() -> None:
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(
            mesh_vertices=torch.zeros(8, 3),
            mesh_triangles=torch.zeros(4, 3, dtype=torch.long),
        ),
        geometry={},
        label="mesh-handle",
        entity_id="mesh-handle",
    )
    action = _bind_action(_motion_generator(), Slide())

    with pytest.raises(ValueError, match="SlideAffordance"):
        _plan_action(
            action,
            _invocation(
                action,
                SlideGoal(semantics, torch.eye(4)),
            ),
            _context(),
        )


def test_slide_requires_primary_end_effector() -> None:
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        label="drawer_handle",
        entity_id="drawer_handle",
    )
    action = _bind_action(_motion_generator(), Slide())
    invocation = SkillInvocation(
        skill_id="slide",
        goal=SlideGoal(semantics, torch.eye(4)),
        binding=SkillBinding(
            owner_id=_ACTION_ENGINES[id(action)].binding_owner_id,
        ),
    )

    with pytest.raises(ValueError, match="missing=.*grasp"):
        action.resolve_request(invocation)


def test_slide_axis_belongs_to_affordance_not_skill_options() -> None:
    assert "translation_axis" not in SlideOptions.__dataclass_fields__


def test_slide_options_reject_invalid_direction() -> None:
    with pytest.raises(ValueError, match="direction"):
        SlideOptions(direction="open")  # type: ignore[arg-type]


def _handover_semantics(
    longest_axis: torch.Tensor = torch.tensor([0.0, 0.0, 1.0]),
) -> tuple[ObjectSemantics, AntipodalAffordance]:
    affordance = AntipodalAffordance(
        mesh_vertices=torch.tensor(
            [[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05], [0.0, 0.05, 0.05]]
        ),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
    )

    def get_object_longest_axis(
        obj_poses: torch.Tensor,
        *,
        max_points: int,
    ) -> torch.Tensor:
        assert max_points <= 1000
        return longest_axis.to(dtype=torch.float32).expand(obj_poses.shape[0], -1)

    def sample_grasps(
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
        obj_longest_axis: torch.Tensor,
        is_positive_part: bool,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        assert obj_poses.shape == (1, 4, 4)
        assert approach_direction.shape == (3,)
        assert obj_longest_axis.shape == (3,)
        grasp_poses = obj_poses.clone()
        if is_positive_part:
            grasp_poses[:, :3, :3] = torch.tensor(
                [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
            )
        else:
            grasp_poses[:, :3, :3] = torch.tensor(
                [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
            )
        return [
            (grasp_poses[index].unsqueeze(0), torch.zeros(1))
            for index in range(obj_poses.shape[0])
        ]

    affordance.get_object_longest_axis = Mock(side_effect=get_object_longest_axis)
    affordance.get_valid_grasp_poses = Mock(side_effect=sample_grasps)
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="handover-object",
        entity_id="handover_object",
    )
    return semantics, affordance


def _handover_context(
    object_pose: torch.Tensor,
    task: TaskState | None = None,
) -> PlanningContext:
    return _dual_context(
        task,
        scene=SceneSnapshot(
            timestamp=0.0,
            version=0,
            entities={"handover_object": EntityState(object_pose)},
        ),
    )


def _mock_packed_arm_planning(
    monkeypatch, generator, module, single_plan, *, packed=True
):
    """Exercise task grouping with the same deterministic per-arm plan fixture.

    Real actor packing and numeric parity are covered by NeuralPlanner tests.
    This spy isolates request dependencies, task order and failure propagation.
    """
    generator.planner.supports_multi_part = packed

    def grouped(motion_generator, requests, motion_policy, interpolation_dt):
        if not packed:
            from embodichain.lab.sim.atomic_skills.primitives._helpers import (
                plan_named_arm_trajectories,
            )

            original_generate = motion_generator.generate

            def generate(states, options):
                with monkeypatch.context() as single:
                    single.setattr(motion_generator, "generate", original_generate)
                    success, positions = single_plan(
                        motion_generator,
                        options.control_part,
                        options.start_qpos,
                        torch.stack([state.xpos for state in states], dim=1),
                        options.sample_count,
                        motion_policy,
                        interpolation_dt,
                    )
                dt = positions.new_full(positions.shape[:2], interpolation_dt)
                dt[:, 0] = 0
                return PlanResult(success=success, positions=positions, dt=dt)

            # Exercise the real generate_multi_part fallback, rather than
            # giving a classical backend a fictional packed capability.
            with monkeypatch.context() as scoped:
                scoped.setattr(motion_generator, "generate", generate)
                return plan_named_arm_trajectories(
                    motion_generator, requests, motion_policy, interpolation_dt
                )
        trajectories = {
            part: single_plan(
                motion_generator,
                part,
                start,
                poses,
                count,
                motion_policy,
                interpolation_dt,
            )
            for part, (start, poses, count) in requests.items()
        }
        return trajectories, {
            "control_parts": list(requests),
            "scene_batch_size": NUM_ENVS,
            "control_part_count": len(requests),
            "actor_batch_size": NUM_ENVS * len(requests),
            "policy_forward_calls": 1,
        }

    spy = Mock(side_effect=grouped)
    monkeypatch.setattr(module + ".plan_named_arm_trajectories", spy)
    return spy


@pytest.mark.no_sim
def test_handover_midpoint_preserves_coincident_roots_per_row() -> None:
    """Torso-rooted arms retain their lifted pose in a mixed embodiment batch."""
    lifted = torch.eye(4).repeat(4, 1, 1)
    lifted[:, :3, 3] = torch.tensor([0.45, 0.12, 0.95])
    source = torch.eye(4).repeat(4, 1, 1)
    destination = source.clone()
    source[0, 0, 3] = -0.3
    destination[0, 0, 3] = 0.3
    source[1, 1, 3] = -0.3
    destination[1, 1, 3] = 0.3
    # Include numerical noise below the one-micrometre separation boundary.
    destination[3, 0, 3] = 1.0e-6
    original = lifted.clone()

    middle = HandOver._middle_object_pose(lifted, source, destination)

    expected = lifted.clone()
    expected[0, 0, 3] = 0.0
    expected[1, 1, 3] = 0.0
    torch.testing.assert_close(middle, expected)
    torch.testing.assert_close(lifted, original)
    torch.testing.assert_close(
        HandOver._middle_object_pose(lifted, destination, source), expected
    )


@pytest.mark.parametrize(
    "planner_type,packed,approach_waypoints",
    [
        ("stub", False, 0),
        ("curobo", False, 0),
        ("curobo", False, 2),
        ("stub", True, 0),
        ("toppra", "sequential", 0),
    ],
)
def test_handover_picks_with_nearer_arm_and_preserves_waypoint_rotations(
    monkeypatch: pytest.MonkeyPatch,
    planner_type: str,
    packed: bool | str,
    approach_waypoints: int,
) -> None:
    generator = _dual_motion_generator()
    generator.planner.cfg.planner_type = planner_type
    action = _bind_action(generator, HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, :3, 3] = torch.tensor([-0.8, 0.1, 0.5])
    final_pose = torch.eye(4)
    final_pose[:3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    final_pose[:3, 3] = torch.tensor([0.4, -0.2, 0.65])
    planned_parts: list[str] = []
    planned_targets: list[torch.Tensor] = []

    def resolve_grasp(
        sampled_affordance: AntipodalAffordance,
        sampled_object_pose: torch.Tensor,
        approach_direction: torch.Tensor,
        grasp_target_id: str,
        *,
        obj_longest_axis: torch.Tensor,
        is_positive_part: torch.Tensor,
        context: PlanningContext,
        sample_key: str,
        **route,
    ) -> AffordanceSample:
        del sampled_affordance, approach_direction, grasp_target_id, obj_longest_axis
        grasp_pose = sampled_object_pose.clone()
        if bool(is_positive_part[0].item()):
            grasp_pose[:, :3, :3] = torch.tensor(
                [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
            )
        else:
            grasp_pose[:, :3, :3] = torch.tensor(
                [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
            )
        return AffordanceSample(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            poses=grasp_pose,
            metadata={"key": sample_key},
        )

    action._resolve_grasp = Mock(side_effect=resolve_grasp)

    def plan_from_start(
        motion_generator: MotionGenerator,
        control_part: str,
        start_qpos: torch.Tensor,
        target_poses: torch.Tensor,
        n_waypoints: int,
        motion_policy: MotionPolicy,
        interpolation_dt: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del motion_generator, motion_policy, interpolation_dt
        planned_parts.append(control_part)
        planned_targets.append(target_poses.clone())
        trajectory = (start_qpos + 0.1).unsqueeze(1).repeat(1, n_waypoints, 1)
        return torch.ones(NUM_ENVS, dtype=torch.bool), trajectory

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over."
        "plan_named_arm_trajectory",
        plan_from_start,
    )
    grouped = (
        _mock_packed_arm_planning(
            monkeypatch,
            generator,
            "embodichain.lab.sim.atomic_skills.primitives.hand_over",
            plan_from_start,
            packed=packed is True,
        )
        if packed
        else None
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=final_pose),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(
            sample_count=24, strategy="motion_gen" if packed else "ik_interp"
        ),
        skill_options=HandOverOptions(
            pre_grasp_distance=0.1,
            lift_height=0.2,
            hand_interp_steps=2,
            approach_waypoints=approach_waypoints,
        ),
    )
    context = _handover_context(object_pose)
    original_task = context.task

    plan = _plan_action(action, invocation, context)

    trajectory = _joint_trajectory(plan)
    assert plan.plan_success.tolist() == [True, True]
    assert trajectory.positions.shape == (NUM_ENVS, 28, DUAL_ROBOT_DOF)
    assert planned_parts == [
        "left_arm",
        "left_arm",
        "left_arm",
        "right_arm",
        "left_arm",
        "right_arm",
        "right_arm",
    ]
    assert [segment.name for segment in plan.segments] == [
        "pickup_approach",
        "pickup_reach",
        "pickup_close",
        "pickup_transport",
        "receive_approach",
        "receive_close",
        "receive_hold",
        "handover_release",
        "source_retreat",
        "place",
        "receive_release",
        "receive_retreat",
    ]

    pickup_call, receive_call = action._resolve_grasp.call_args_list
    expected_axis = torch.tensor([[0.0, 0.0, 1.0]]).expand(NUM_ENVS, -1)
    assert torch.equal(pickup_call.kwargs["obj_longest_axis"], expected_axis)
    assert pickup_call.kwargs["is_positive_part"].tolist() == [False, False]

    pickup_grasp_rotation = planned_targets[1][:, 0, :3, :3]
    assert torch.allclose(
        planned_targets[2][:, :, :3, :3],
        pickup_grasp_rotation[:, None].expand(-1, 2, -1, -1),
    )
    # Each empty hand reaches its pre-grasp on a straight line from its start
    # TCP pose, which the test robot reports at the origin.
    fractions = torch.arange(1, approach_waypoints + 2) / (approach_waypoints + 1)
    for approach, pre_grasp_index in (
        (planned_targets[0], -1),
        (planned_targets[3], -2),
    ):
        keyframes = approach[:, : approach_waypoints + 1, :3, 3]
        assert approach.shape[1] == approach_waypoints - pre_grasp_index
        torch.testing.assert_close(
            keyframes,
            approach[:, pre_grasp_index, None, :3, 3] * fractions[None, :, None],
        )
    receive_grasp_rotation = planned_targets[3][:, -1, :3, :3]
    assert torch.allclose(
        planned_targets[5][:, :, :3, :3],
        receive_grasp_rotation[:, None].expand(-1, 2, -1, -1),
    )
    assert torch.allclose(
        planned_targets[5][:, 0, :3, 3],
        torch.tensor([[0.4, -0.2, 0.7], [0.4, -0.2, 0.7]]),
    )
    assert torch.allclose(
        planned_targets[5][:, 1, :3, 3],
        torch.tensor([[0.4, -0.2, 0.65], [0.4, -0.2, 0.65]]),
    )
    assert torch.allclose(
        planned_targets[5][:, 0, 2, 3],
        planned_targets[3][:, -1, 2, 3],
    )

    pickup_close_end = plan.segment("pickup_close").stop - 1
    receive_close_end = plan.segment("receive_close").stop - 1
    receive_hold = plan.segment("receive_hold")
    handover_release_end = plan.segment("handover_release").stop - 1
    receive_release_end = plan.segment("receive_release").stop - 1
    positions = trajectory.positions
    # The empty-hand approach ends at an explicit pre-grasp waypoint; its
    # following reach is a distinct phase that expansion cannot perturb.
    pre_grasp = plan.segment("pickup_approach").stop - 1
    grasp = plan.segment("pickup_reach").stop - 1
    assert torch.allclose(
        positions[:, pre_grasp, :ARM_DOF], torch.full((NUM_ENVS, ARM_DOF), 0.1)
    )
    assert torch.allclose(
        positions[:, grasp, :ARM_DOF], torch.full((NUM_ENVS, ARM_DOF), 0.2)
    )
    assert torch.all(
        positions[:, pickup_close_end, DUAL_ARM_DOF : DUAL_ARM_DOF + 2] == 1
    )
    assert torch.all(positions[:, pickup_close_end, DUAL_ARM_DOF + 2 :] == 0)
    assert torch.all(positions[:, receive_close_end, DUAL_ARM_DOF:] == 1)
    assert torch.all(
        positions[:, receive_hold.start : receive_hold.stop, DUAL_ARM_DOF:] == 1
    )
    assert torch.all(
        positions[:, handover_release_end, DUAL_ARM_DOF : DUAL_ARM_DOF + 2] == 0
    )
    assert torch.all(positions[:, handover_release_end, DUAL_ARM_DOF + 2 :] == 1)
    assert torch.all(positions[:, receive_release_end, DUAL_ARM_DOF:] == 0)
    # The open source hand stays withdrawn throughout delivery and release.
    withdrawn = positions[:, plan.segment("source_retreat").stop - 1, :ARM_DOF]
    torch.testing.assert_close(
        positions[:, plan.segment("place").start :, :ARM_DOF],
        withdrawn[:, None].expand(
            -1, positions.shape[1] - plan.segment("place").start, -1
        ),
    )
    assert dict(plan.expected_effects.held_object_updates) == {
        "left_arm": None,
        "right_arm": None,
    }
    assert set(plan.effect_candidates.held_object_updates) == {
        "left_arm",
        "right_arm",
    }
    assert all(
        isinstance(candidate, HeldObjectState)
        for candidate in plan.effect_candidates.held_object_updates.values()
    )
    assert context.task is original_task
    if packed:
        grouped.assert_called_once()
        requests = grouped.call_args.args[1]
        torch.testing.assert_close(
            requests["left_arm"][0], torch.full((NUM_ENVS, ARM_DOF), 0.2)
        )
        torch.testing.assert_close(
            requests["right_arm"][0], torch.zeros(NUM_ENVS, ARM_DOF)
        )
        if packed is True:
            group = plan.diagnostics.metadata["packed_motion_groups"][0]
            assert group["stages"] == ["pickup_transport", "receive_approach"]
            assert group["actor_batch_size"] == 2 * NUM_ENVS
        else:
            assert "packed_motion_groups" not in plan.diagnostics.metadata
    assert plan.scene_dependencies == ("handover_object",)
    assert plan.scene_dependency_monitor_until == {
        "handover_object": plan.segment("pickup_close").start
    }


def test_handover_grasp_backoff_preserves_object_relative_calibration() -> None:
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    pose[:, :3, 3] = torch.tensor([-0.8, 0.1, 0.5])
    action._resolve_grasp = Mock(
        side_effect=lambda _affordance, sampled_pose, *_args, **kwargs: AffordanceSample(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            poses=sampled_pose.clone(),
            metadata={"key": kwargs["sample_key"]},
        )
    )
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="hand_over",
            goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
            binding=_dual_binding(action, "source", "destination"),
            motion_policy=MotionPolicy(strategy="ik_interp", sample_count=24),
            skill_options=HandOverOptions(
                grasp_retract_distance=0.01, hand_interp_steps=2
            ),
        ),
        _handover_context(pose),
    )
    assert plan.plan_success.all()
    for candidate in plan.effect_candidates.held_object_updates.values():
        torch.testing.assert_close(
            candidate.object_to_eef[:, :3, 3],
            torch.tensor([0.0, 0.0, -0.01]).expand(NUM_ENVS, -1),
        )


def test_handover_preserves_extended_pickup_phase_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native planner timing may extend both sides of the pre-grasp boundary."""
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, :3, 3] = torch.tensor([-0.8, 0.1, 0.5])
    context = _handover_context(object_pose)
    final_pose = torch.eye(4)
    final_pose[:3, 3] = torch.tensor([0.4, -0.2, 0.65])
    action._resolve_grasp = Mock(
        side_effect=lambda _affordance, sampled_pose, *_args, **kwargs: AffordanceSample(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            poses=sampled_pose.clone(),
            metadata={"key": kwargs["sample_key"]},
        )
    )
    phase_names = (
        "pickup_approach",
        "pickup_reach",
        "pickup_transport",
        "receive_approach",
        "source_retreat",
        "place",
        "receive_retreat",
    )
    extra_samples = {"pickup_approach": 2, "pickup_reach": 3}
    planned_paths: dict[str, torch.Tensor] = {}

    def plan_from_start(
        motion_generator: MotionGenerator,
        control_part: str,
        start_qpos: torch.Tensor,
        target_poses: torch.Tensor,
        n_waypoints: int,
        motion_policy: MotionPolicy,
        interpolation_dt: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del (
            motion_generator,
            control_part,
            target_poses,
            motion_policy,
            interpolation_dt,
        )
        name = phase_names[len(planned_paths)]
        weights = torch.linspace(0, 1, n_waypoints + extra_samples.get(name, 0))
        path = start_qpos[:, None] + weights[None, :, None] * 0.1
        planned_paths[name] = path
        return torch.ones(NUM_ENVS, dtype=torch.bool), path

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over."
        "plan_named_arm_trajectory",
        plan_from_start,
    )
    sample_count = 24
    options = HandOverOptions(
        pre_grasp_distance=0.1,
        lift_height=0.2,
        hand_interp_steps=2,
        hold_steps=4,
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=final_pose),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=sample_count),
        skill_options=options,
    )

    plan = _plan_action(action, invocation, context)

    trajectory = _joint_trajectory(plan)
    assert plan.plan_success.tolist() == [True, True]
    assert trajectory.waypoint_count == (
        sample_count + options.hold_steps + sum(extra_samples.values())
    )
    approach = plan.segment("pickup_approach")
    reach = plan.segment("pickup_reach")
    close = plan.segment("pickup_close")
    expected_approach = planned_paths["pickup_approach"]
    # The reach's first sample repeats the exported pre-grasp waypoint.
    expected_reach = planned_paths["pickup_reach"][:, 1:]
    assert approach.waypoint_count == expected_approach.shape[1]
    assert reach.waypoint_count == expected_reach.shape[1]
    torch.testing.assert_close(
        trajectory.positions[:, approach.start : approach.stop, :ARM_DOF],
        expected_approach,
    )
    torch.testing.assert_close(
        trajectory.positions[:, reach.start : reach.stop, :ARM_DOF], expected_reach
    )
    torch.testing.assert_close(
        trajectory.positions[:, approach.stop - 1, :ARM_DOF],
        planned_paths["pickup_reach"][:, 0],
    )
    torch.testing.assert_close(
        trajectory.positions[:, close.start, :ARM_DOF], expected_reach[:, -1]
    )
    assert plan.segments[0].start == 0
    assert all(
        first.stop == second.start
        for first, second in zip(plan.segments, plan.segments[1:])
    )
    assert plan.segments[-1].stop == trajectory.waypoint_count
    assert plan.scene_dependency_monitor_until == {"handover_object": close.start}


@pytest.mark.parametrize("hold_steps", [0, 4])
def test_handover_mixed_directions_pad_each_phase_to_shared_lengths(
    hold_steps: int,
) -> None:
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = torch.tensor([-0.8, 0.8])
    context = _handover_context(object_pose)
    options = HandOverOptions(hand_interp_steps=2, hold_steps=hold_steps)
    requested = action._compute_segment_lengths(24, options)
    first_lengths = dict(requested)
    second_lengths = dict(requested)
    first_lengths["pickup_approach"] += 2
    second_lengths["pickup_transport"] += 3

    def directional_plan(
        lengths: dict[str, int],
        value_offset: float,
    ) -> SimpleNamespace:
        parts = [
            torch.full(
                (NUM_ENVS, length, DUAL_ROBOT_DOF),
                value_offset + index,
            )
            for index, length in enumerate(lengths.values())
        ]
        pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
        return SimpleNamespace(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            trajectory=torch.cat(parts, dim=1),
            segment_lengths=lengths,
            handover_object_to_eef=pose,
            handover_grasp_xpos=pose,
            receive_object_to_eef=pose,
            receive_grasp_xpos=pose,
            affordance_samples={},
            policy_batching=None,
        )

    action._plan_direction = Mock(
        side_effect=(
            directional_plan(first_lengths, 10.0),
            directional_plan(second_lengths, 20.0),
        )
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=options,
    )

    plan = _plan_action(action, invocation, context)

    shared_lengths = {
        name: max(first_lengths[name], second_lengths[name]) for name in requested
    }
    assert plan.plan_success.tolist() == [True, True]
    assert {segment.name: segment.waypoint_count for segment in plan.segments} == {
        name: length for name, length in shared_lengths.items() if length
    }
    assert _joint_trajectory(plan).waypoint_count == sum(shared_lengths.values())
    first_call, second_call = action._plan_direction.call_args_list
    assert first_call.args[-2] is not second_call.args[-2]


def test_handover_can_end_with_receiving_resource_holding_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transfer-only mode stops after source release and publishes held state."""
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, :3, 3] = torch.tensor([-0.8, 0.1, 0.5])

    action._resolve_grasp = Mock(
        side_effect=lambda _affordance, sampled_pose, *_args, **kwargs: AffordanceSample(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            poses=sampled_pose.clone(),
            metadata={"key": kwargs["sample_key"]},
        )
    )

    def plan_from_start(
        motion_generator: MotionGenerator,
        control_part: str,
        start_qpos: torch.Tensor,
        target_poses: torch.Tensor,
        n_waypoints: int,
        motion_policy: MotionPolicy,
        interpolation_dt: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del (
            motion_generator,
            control_part,
            target_poses,
            motion_policy,
            interpolation_dt,
        )
        trajectory = start_qpos.unsqueeze(1).repeat(1, n_waypoints, 1)
        return torch.ones(NUM_ENVS, dtype=torch.bool), trajectory

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over."
        "plan_named_arm_trajectory",
        plan_from_start,
    )
    final_pose = torch.eye(4)
    final_pose[2, 3] = 2.0
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=final_pose),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=18),
        skill_options=HandOverOptions(
            hand_interp_steps=2,
            release_at_target=False,
            arm_selection="bound",
        ),
    )
    context = _handover_context(object_pose)

    plan = _plan_action(action, invocation, context)

    assert plan.plan_success.tolist() == [True, True]
    assert [segment.name for segment in plan.segments] == [
        "pickup_approach",
        "pickup_reach",
        "pickup_close",
        "pickup_transport",
        "receive_approach",
        "receive_close",
        "receive_hold",
        "handover_release",
        "source_retreat",
    ]
    projected = plan.expected_effects.apply(
        context.task,
        torch.ones(NUM_ENVS, dtype=torch.bool),
    )
    assert plan.expected_effects.held_object_updates["left_arm"] is None
    assert projected.get_held_object("left_arm") is None
    received = projected.get_held_object("right_arm")
    assert isinstance(received, HeldObjectState)
    assert received.env_mask is not None and received.env_mask.tolist() == [True, True]
    assert all(
        candidate.env_mask is not None and candidate.env_mask.tolist() == [True, True]
        for candidate in plan.effect_candidates.held_object_updates.values()
        if isinstance(candidate, HeldObjectState)
    )
    assert plan.scene_dependency_monitor_until == {
        "handover_object": plan.segment("pickup_close").start
    }
    trajectory = _joint_trajectory(plan)
    assert torch.all(trajectory.positions[:, -1, DUAL_ARM_DOF : DUAL_ARM_DOF + 2] == 0)
    assert torch.all(trajectory.positions[:, -1, DUAL_ARM_DOF + 2 :] == 1)


@pytest.mark.parametrize(
    ("packed", "fallback", "source_hand_hold"),
    [
        (False, False, "observed"),
        (True, False, "observed"),
        ("sequential", False, "observed"),
        (False, True, "observed"),
        (False, False, "grasp"),
    ],
)
def test_handover_existing_hold_uses_root_midpoint_and_absolute_height(
    monkeypatch: pytest.MonkeyPatch,
    packed: bool | str,
    fallback: bool,
    source_hand_hold: str,
) -> None:
    """The receiver enters diagonally from its embodiment side."""
    generator = _dual_motion_generator()
    action = _bind_action(generator, HandOver())
    semantics, _ = _handover_semantics()
    held = _held(semantics, env_mask=torch.ones(NUM_ENVS, dtype=torch.bool))
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"left_arm": held},
    )
    jaw_swap = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0]))
    action._resolve_grasp = Mock(
        side_effect=lambda _affordance, sampled_pose, *_args, **kwargs: AffordanceSample(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            poses=sampled_pose @ jaw_swap,
            metadata={"key": kwargs["sample_key"]},
        )
    )
    planned_targets: list[torch.Tensor] = []

    def plan_from_start(
        motion_generator: MotionGenerator,
        control_part: str,
        start_qpos: torch.Tensor,
        target_poses: torch.Tensor,
        n_waypoints: int,
        motion_policy: MotionPolicy,
        interpolation_dt: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del motion_generator, motion_policy, interpolation_dt
        planned_targets.append(target_poses.clone())
        trajectory = start_qpos.unsqueeze(1).repeat(1, n_waypoints, 1)
        ok = torch.ones(NUM_ENVS, dtype=torch.bool)
        if fallback and control_part == "right_arm":
            ok[1] = target_poses[1, -1, 0, 0] < 0
        return ok, trajectory

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over."
        "plan_named_arm_trajectory",
        plan_from_start,
    )
    grouped = (
        _mock_packed_arm_planning(
            monkeypatch,
            generator,
            "embodichain.lab.sim.atomic_skills.primitives.hand_over",
            plan_from_start,
            packed=packed is True,
        )
        if packed
        else None
    )
    exchange = torch.eye(4)
    exchange[0, 3] = 0.6
    exchange[1, 3] = 0.4
    exchange[2, 3] = 0.05
    placement = torch.eye(4)
    placement[:3, 3] = torch.tensor([0.3, -0.2, 0.1])

    context = _handover_context(torch.eye(4).repeat(NUM_ENVS, 1, 1), task)
    source_hand_qpos = torch.tensor([[0.35, 0.45], [0.55, 0.65]])
    qpos = context.robot.qpos.clone()
    qpos[:, DUAL_ARM_DOF : DUAL_ARM_DOF + HAND_DOF] = source_hand_qpos
    context = replace(
        context,
        robot=replace(context.robot, qpos=qpos),
        scene=replace(
            context.scene,
            entities={
                **context.scene.entities,
                "handover_target": EntityState(exchange),
            },
        ),
    )

    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=SceneEntityPose("handover_target")),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(
            sample_count=60, strategy="motion_gen" if packed else "ik_interp"
        ),
        skill_options=HandOverOptions(
            release_at_target=False,
            receive_pick_object_part="center",
            pickup_approach_tolerance_deg=5,
            receive_approach_tolerance_deg=20,
            source_hand_hold=source_hand_hold,
            downstream_object_target_poses=(placement,),
        ),
    )
    request = action.resolve_request(invocation)
    plan = action.plan(request, context)

    assert plan.plan_success.tolist() == [True, True]
    # Even a geometric provider must reject an unreachable next placement.
    if not packed and not fallback and source_hand_hold == "observed":
        with monkeypatch.context() as blocked:

            def check_targets(*args, collision_checker):
                assert collision_checker is action.motion_generator
                return torch.tensor([[True], [False]])

            blocked.setattr(
                "embodichain.lab.sim.atomic_skills.primitives.hand_over.reachable_path",
                check_targets,
            )
            assert action.plan(request, context).plan_success.tolist() == [True, False]
    (follow,) = action._resolve_grasp.call_args.kwargs["follow_targets"]
    torch.testing.assert_close(follow, placement.expand(NUM_ENVS, -1, -1))
    if packed:
        grouped.assert_called_once()
        if packed is True:
            assert plan.diagnostics.metadata["packed_motion_groups"][0]["stages"] == [
                "transfer",
                "approach",
            ]
        else:
            assert "packed_motion_groups" not in plan.diagnostics.metadata
    grasp_call = action._resolve_grasp.call_args
    received = plan.effect_candidates.held_object_updates["right_arm"]
    rotations = torch.eye(3).repeat(NUM_ENVS, 1, 1)
    if fallback:
        rotations[1] = jaw_swap[:3, :3]
    torch.testing.assert_close(received.object_to_eef[:, :3, :3], rotations)
    reported = plan.diagnostics.metadata["affordance_sample"]["receive_grasp"][
        "selected_poses"
    ]
    torch.testing.assert_close(torch.tensor(reported), received.grasp_xpos)
    expected = torch.tensor([-math.sin(math.pi / 3), 0.0, -0.5]).expand(NUM_ENVS, -1)
    torch.testing.assert_close(grasp_call.args[2], expected)
    preview = action._preview_grasp_approaches(request, context, from_held=True)
    assert set(preview) == {"right_hand"}
    direction, tolerance = preview["right_hand"]
    torch.testing.assert_close(direction, expected)
    assert tolerance == 20
    assert grasp_call.kwargs["obj_longest_axis"] is None
    torch.testing.assert_close(
        grasp_call.kwargs["center_axis"],
        torch.tensor([[0.0, 0.0, 1.0]]).expand(NUM_ENVS, -1),
    )
    # Root geometry owns the shared-workspace coordinate. The provider's x/y
    # values are final-delivery hints and cannot bias a transfer-only route.
    torch.testing.assert_close(
        planned_targets[0][:, 0, :2, 3],
        torch.zeros(NUM_ENVS, 2),
    )
    # The configured provider still owns the absolute safe exchange height;
    # existing-hold mode must not add lift_height once more.
    torch.testing.assert_close(
        planned_targets[0][:, 0, 2, 3],
        torch.full((NUM_ENVS,), 0.05),
    )
    assert [segment.name for segment in plan.segments] == [
        "transfer",
        "receive_approach",
        "receive_close",
        "receive_hold",
        "handover_release",
        "source_retreat",
    ]
    assert plan.scene_dependencies == ("handover_object", "handover_target")
    assert plan.scene_dependency_monitor_until == {"handover_object": 0}
    trajectory = _joint_trajectory(plan).positions
    transfer = plan.segment("transfer")
    release = plan.segment("handover_release")
    # The source holds its observed closure, or on request its grasp command (1).
    held_hand_qpos = (
        source_hand_qpos
        if source_hand_hold == "observed"
        else torch.ones_like(source_hand_qpos)
    )
    torch.testing.assert_close(
        trajectory[
            :, transfer.start : release.start, DUAL_ARM_DOF : DUAL_ARM_DOF + HAND_DOF
        ],
        held_hand_qpos[:, None].expand(-1, release.start - transfer.start, -1),
    )
    torch.testing.assert_close(
        trajectory[:, release.start, DUAL_ARM_DOF : DUAL_ARM_DOF + HAND_DOF],
        held_hand_qpos,
    )


@pytest.mark.no_sim
def test_handover_exchange_candidates_move_toward_the_arm_roots() -> None:
    exchange = torch.eye(4).repeat(2, 1, 1)
    exchange[:, :3, 3] = torch.tensor([0.0, 0.4, 0.9])
    source = torch.eye(4).repeat(2, 1, 1)
    destination = source.clone()
    source[:, :3, 3] = torch.tensor([-0.3, -0.4, 0.8])
    destination[:, :3, 3] = torch.tensor([0.3, -0.4, 0.8])
    # Torso-rooted arms keep the exchange, as the root midpoint does.
    destination[1, :3, 3] = source[1, :3, 3]

    candidates = HandOver._exchange_candidates(exchange, source, destination)

    assert [c[0, 1, 3].item() for c in candidates] == pytest.approx([0.2, 0.0, -0.2])
    for candidate in candidates:
        torch.testing.assert_close(candidate[0, [0, 2], 3], torch.tensor([0.0, 0.9]))
        torch.testing.assert_close(candidate[1], exchange[1])


@pytest.mark.parametrize("toward_arm_roots", [False, True])
def test_handover_existing_hold_moves_an_exchange_the_receiver_cannot_reach(
    monkeypatch: pytest.MonkeyPatch, toward_arm_roots: bool
) -> None:
    """The receiver takes the object where the arms reach it, not where it was lifted."""
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    # The source TCP is at the origin and holds the object 0.4 m in front of it.
    object_to_eef = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_to_eef[:, 1, 3] = -0.4
    held = HeldObjectState(
        semantics=semantics,
        object_to_eef=object_to_eef,
        grasp_xpos=torch.eye(4).repeat(NUM_ENVS, 1, 1),
        env_mask=torch.ones(NUM_ENVS, dtype=torch.bool),
    )
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"left_arm": held})
    # The receiver has a grasp only within 0.25 m of the arm roots' line.
    action._resolve_grasp = Mock(
        side_effect=lambda _affordance, sampled_pose, *_args, **kwargs: AffordanceSample(
            success=sampled_pose[:, 1, 3] <= 0.25,
            poses=sampled_pose.clone(),
            metadata={"key": kwargs["sample_key"]},
        )
    )
    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over.reachable_path",
        lambda robot, part, start, env_ids, waypoints, **_: torch.ones(
            NUM_ENVS, 1, dtype=torch.bool
        ),
    )
    planned_targets: list[torch.Tensor] = []

    def plan_from_start(
        motion_generator, control_part, start_qpos, target_poses, n_waypoints, *_
    ):
        planned_targets.append(target_poses.clone())
        return torch.ones(NUM_ENVS, dtype=torch.bool), start_qpos.unsqueeze(1).repeat(
            1, n_waypoints, 1
        )

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over."
        "plan_named_arm_trajectory",
        plan_from_start,
    )
    exchange = torch.eye(4)
    exchange[2, 3] = 0.05
    context = _handover_context(torch.eye(4).repeat(NUM_ENVS, 1, 1), task)
    context = replace(
        context,
        scene=replace(
            context.scene,
            entities={
                **context.scene.entities,
                "handover_target": EntityState(exchange),
            },
        ),
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=SceneEntityPose("handover_target")),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=60, strategy="ik_interp"),
        skill_options=HandOverOptions(
            release_at_target=False,
            receive_pick_object_part="center",
            exchange_toward_arm_roots=toward_arm_roots,
        ),
    )
    plan = action.plan(action.resolve_request(invocation), context)

    if not toward_arm_roots:
        # The exchange stays 0.4 m in front of the roots, out of the receiver's reach.
        assert plan.plan_success.tolist() == [False, False]
        return
    assert plan.plan_success.tolist() == [True, True]
    # Half way to the roots is the first exchange with a receiving grasp; the
    # receiving grasp and the source transfer both use it.
    torch.testing.assert_close(
        action._resolve_grasp.call_args.args[1][:, :3, 3],
        torch.tensor([0.0, 0.2, 0.05]).expand(NUM_ENVS, -1),
    )
    torch.testing.assert_close(
        planned_targets[0][:, 0, :3, 3],
        torch.tensor([0.0, -0.2, 0.05]).expand(NUM_ENVS, -1),
    )


@pytest.mark.parametrize(("lift_height", "source_y"), [(0.0, 0.0), (0.2, -0.1)])
def test_handover_existing_hold_moves_an_exchange_whose_retreat_rise_is_out_of_reach(
    monkeypatch: pytest.MonkeyPatch, lift_height: float, source_y: float
) -> None:
    """The source hand must reach every retreat pose, including the final rise."""
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    # The source TCP is at the origin and holds the object 0.4 m in front of it.
    object_to_eef = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_to_eef[:, 1, 3] = -0.4
    held = HeldObjectState(
        semantics=semantics,
        object_to_eef=object_to_eef,
        grasp_xpos=torch.eye(4).repeat(NUM_ENVS, 1, 1),
        env_mask=torch.ones(NUM_ENVS, dtype=torch.bool),
    )
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"left_arm": held})
    action._resolve_grasp = Mock(
        side_effect=lambda _affordance, sampled_pose, *_args, **kwargs: AffordanceSample(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            poses=sampled_pose.clone(),
            metadata={"key": kwargs["sample_key"]},
        )
    )

    def reachable(robot, part, start, env_ids, waypoints, **_):
        # The source arm reaches TCPs within 0.42 m of (0, -0.4, 0).
        if part != "left_arm":
            return torch.ones(NUM_ENVS, 1, dtype=torch.bool)
        positions = torch.stack([pose[:, 0, :3, 3] for pose in waypoints], dim=1)
        distance = torch.linalg.vector_norm(
            positions - torch.tensor([0.0, -0.4, 0.0]), dim=-1
        )
        return (distance <= 0.42).all(dim=1, keepdim=True)

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over.reachable_path",
        reachable,
    )
    planned_targets: list[torch.Tensor] = []

    def plan_from_start(
        motion_generator, control_part, start_qpos, target_poses, n_waypoints, *_
    ):
        planned_targets.append(target_poses.clone())
        return torch.ones(NUM_ENVS, dtype=torch.bool), start_qpos.unsqueeze(1).repeat(
            1, n_waypoints, 1
        )

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over."
        "plan_named_arm_trajectory",
        plan_from_start,
    )
    exchange = torch.eye(4)
    exchange[2, 3] = 0.05
    context = _handover_context(torch.eye(4).repeat(NUM_ENVS, 1, 1), task)
    context = replace(
        context,
        scene=replace(
            context.scene,
            entities={
                **context.scene.entities,
                "handover_target": EntityState(exchange),
            },
        ),
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=SceneEntityPose("handover_target")),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=60, strategy="ik_interp"),
        skill_options=HandOverOptions(
            release_at_target=False,
            receive_pick_object_part="center",
            retreat_distance=0.02,
            lift_height=lift_height,
            exchange_toward_arm_roots=True,
        ),
    )
    plan = action.plan(action.resolve_request(invocation), context)

    assert plan.plan_success.tolist() == [True, True]
    # The source TCP at the exchange retreats down to 0.03 m and rises by the
    # lift height. Risen to 0.23 m at the origin, it is out of reach; a quarter
    # of the way toward the roots, the whole retreat is reached.
    torch.testing.assert_close(
        planned_targets[0][:, 0, :3, 3],
        torch.tensor([0.0, source_y, 0.05]).expand(NUM_ENVS, -1),
    )


@pytest.mark.parametrize("sampling_enabled", [False, True])
def test_handover_center_grasp_rejects_lower_cost_outer_candidates(
    sampling_enabled: bool,
) -> None:
    """Center mode selects the object's middle third, not either end."""
    action = _bind_action(_dual_motion_generator(), HandOver())
    vertices = torch.tensor(
        [
            [-0.1, -0.1, -1.0],
            [0.1, -0.1, -1.0],
            [0.1, 0.1, 1.0],
            [-0.1, 0.1, 1.0],
        ],
        dtype=torch.float32,
    )
    affordance = AntipodalAffordance(
        mesh_vertices=vertices,
        mesh_triangles=torch.tensor([[0, 1, 2], [0, 2, 3]]),
    )
    candidates = torch.eye(4).repeat(5, 1, 1)
    candidates[:, 2, 3] = torch.tensor([0.8, 0.0, -0.8, 0.0, 0.0])
    # Two cheaper center grasps face backwards or lie at the 20° boundary.
    candidates[3, :3, 1:3] *= -1
    candidates[4, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([math.radians(20), 0.0, 0.0])
    )
    costs = torch.tensor([0.0, 1.0, 0.5, 0.0, 0.2])
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[(candidates, costs) for _ in range(NUM_ENVS)]
    )

    context = _handover_context(torch.eye(4).repeat(NUM_ENVS, 1, 1))
    if sampling_enabled:
        context = replace(
            context,
            affordance_sampling=AffordanceSamplingContext(count=NUM_ENVS, seed=7),
        )
    sample = action._resolve_grasp(
        affordance,
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        torch.tensor([[0.0, 0.0, 1.0]]).expand(NUM_ENVS, -1),
        "right_hand",
        obj_longest_axis=None,
        is_positive_part=torch.ones(NUM_ENVS, dtype=torch.bool),
        center_axis=torch.tensor([[0.0, 0.0, 1.0]]).expand(NUM_ENVS, -1),
        context=context,
        sample_key="handover:center_grasp",
        hand_commands=(torch.zeros(NUM_ENVS, 1), torch.ones(NUM_ENVS, 1)),
        arm=JointPositionTarget("right_arm", (0,)),
        start_eef=torch.eye(4).expand(NUM_ENVS, -1, -1),
        pre_grasp_distance=0.05,
    )

    assert sample.success.tolist() == [True, True]
    torch.testing.assert_close(sample.poses[:, 2, 3], torch.zeros(NUM_ENVS))
    assert sample.metadata["candidate_ids"] == [4, 1 if sampling_enabled else 4]
    assert sample.metadata["valid_candidate_counts"] == [2, 2]


@pytest.mark.parametrize("center", [True, False])
def test_handover_legacy_label_callback_retains_requested_region(center: bool) -> None:
    action = _bind_action(_dual_motion_generator(), HandOver())
    objects = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    axis = objects[:, :3, 2]
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[:, 2, 3] = torch.tensor([0.1, -0.8, 0.8])

    def legacy(
        vertices,
        triangles,
        attrs,
        objects,
        direction,
        *,
        axis,
        positive,
        middle_only,
        tcp_tolerance_deg,
        on_support,
        pose_adjustment,
    ):
        order = torch.tensor([0]) if middle_only else torch.arange(3)
        return poses, order.expand(NUM_ENVS, -1), "legacy"

    _GRASP_GENERATORS[id(action)].validated_labels = legacy
    sample = action._resolve_grasp(
        AntipodalAffordance(
            mesh_vertices=torch.tensor(
                [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.1, 0.0]]
            ),
            mesh_triangles=torch.tensor([[0, 1, 2]]),
        ),
        objects,
        axis,
        "right_hand",
        obj_longest_axis=None if center else axis,
        center_axis=axis if center else None,
        middle_gap=0.6,
        is_positive_part=torch.tensor([True, False]),
        context=_handover_context(objects),
        sample_key="receive",
        hand_commands=(torch.zeros(NUM_ENVS, 1), torch.ones(NUM_ENVS, 1)),
        arm=JointPositionTarget("right_arm", (0,)),
        start_eef=objects,
        pre_grasp_distance=0.05,
    )
    assert sample.success.all()
    assert sample.metadata["candidate_ids"] == ([0, 0] if center else [2, 1])


def test_handover_uses_source_side_for_pickup_under_the_gripper() -> None:
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    # The test TCP starts at the origin and the left arm root is at (-1, 0, 0).
    # Only the first object lies inside the 10 cm pre-grasp clearance in XY.
    near_offset, far_offset = 0.02, 0.20
    object_pose[:, 1, 3] = torch.tensor([near_offset, far_offset])
    object_pose[:, 2, 3] = 0.5
    action._resolve_grasp = Mock(wraps=action._resolve_grasp)
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=HandOverOptions(
            arm_selection="bound", pre_grasp_distance=0.1, hand_interp_steps=2
        ),
    )

    plan = _plan_action(action, invocation, _handover_context(object_pose))

    assert plan.plan_success.tolist() == [True, True]
    pickup, _ = action._resolve_grasp.call_args_list
    horizontal = math.sqrt(3) / 2
    near_x = horizontal / math.hypot(1.0, near_offset)
    torch.testing.assert_close(
        pickup.args[2],
        torch.tensor([[near_x, near_x * near_offset, -0.5], [0.0, horizontal, -0.5]]),
    )


def test_handover_horizontal_mode_receives_from_side_at_opposite_end() -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, HandOver())
    semantics, _ = _handover_semantics(torch.tensor([1.0, 0.0, 0.0]))
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, :3, 3] = torch.tensor([-0.8, 0.2, 0.5])

    def resolve_grasp(
        affordance: AntipodalAffordance,
        sampled_object_pose: torch.Tensor,
        approach_direction: torch.Tensor,
        grasp_target_id: str,
        *,
        obj_longest_axis: torch.Tensor,
        is_positive_part: torch.Tensor,
        context: PlanningContext,
        sample_key: str,
        **route,
    ) -> AffordanceSample:
        del (
            affordance,
            approach_direction,
            grasp_target_id,
            obj_longest_axis,
            is_positive_part,
        )
        return AffordanceSample(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            poses=sampled_object_pose,
            metadata={"key": sample_key},
        )

    action._resolve_grasp = Mock(side_effect=resolve_grasp)
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=HandOverOptions(hand_interp_steps=2),
    )

    plan = _plan_action(action, invocation, _handover_context(object_pose))

    assert plan.plan_success.tolist() == [True, True]
    pickup_call, receive_call = action._resolve_grasp.call_args_list
    downward = torch.tensor([0.0, 0.0, -1.0])
    expected_axis = torch.tensor([[1.0, 0.0, 0.0]]).expand(NUM_ENVS, -1)
    assert torch.equal(pickup_call.args[2], downward.expand(NUM_ENVS, -1))
    assert torch.equal(pickup_call.kwargs["obj_longest_axis"], expected_axis)
    assert pickup_call.kwargs["is_positive_part"].tolist() == [True, True]
    torch.testing.assert_close(
        receive_call.args[2],
        torch.tensor([0.0, math.sqrt(3) / 2, -0.5]).expand(NUM_ENVS, -1),
    )
    assert torch.equal(receive_call.kwargs["obj_longest_axis"], expected_axis)
    assert receive_call.kwargs["is_positive_part"].tolist() == [False, False]


@pytest.mark.parametrize(
    "options,expected_sides",
    [
        ({}, (1, 1)),
        ({"receive_prefer_least_joint_motion": True}, (1, 0)),
        ({"receive_prefer_least_joint_motion_within_pair": True}, (1, 0)),
        ({"pickup_prefer_least_joint_motion_within_pair": True}, (0, 1)),
    ],
)
def test_handover_selects_arm_per_environment(
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, bool],
    expected_sides: tuple[int, int],
) -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, HandOver())
    physical = _StubGraspPoseGenerator()
    tested = torch.eye(4).repeat(3, 1, 1)
    tested[0, :3, :2] *= -1
    tested[2, :3, 1:3] *= -1
    # Isolate wrist-side selection with two upright requests for this label pair.
    direction = tested[:2, :3, 2]
    valid = torch.ones(NUM_ENVS, dtype=torch.bool)
    action._downward_diagonal_approach_direction = Mock(return_value=(direction, valid))
    default_ik = generator.robot.compute_batch_ik.side_effect

    def ik(pose, **kwargs):
        success, qpos = default_ik(pose=pose, **kwargs)
        # The unrotated wrist is closer in angle, but takes more joint travel.
        qpos[..., 0] += (pose[..., 0, 0] + 1) * 0.1
        return success, qpos

    generator.robot.compute_batch_ik.side_effect = ik
    physical.validated_labels = Mock(
        return_value=(
            tested,
            torch.tensor([[2, -1], [0, 1]]).expand(NUM_ENVS, -1, -1),
            "pgi",
        )
    )
    providers = {"left_hand": physical, "right_hand": _GRASP_GENERATORS[id(action)]}
    monkeypatch.setattr(
        type(action.planning_services),
        "grasp_pose_generator",
        lambda services, target_id: providers[target_id],
    )
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = torch.tensor([-0.8, 0.8])
    object_pose[:, 1, 3] = 0.2
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=HandOverOptions(hand_interp_steps=2, **options),
    )

    plan = _plan_action(action, invocation, _handover_context(object_pose))

    trajectory = _joint_trajectory(plan)
    assert plan.plan_success.tolist() == [True, True]
    pickup_close_end = plan.segment("pickup_close").stop - 1
    positions = trajectory.positions[:, pickup_close_end]
    assert torch.all(positions[0, DUAL_ARM_DOF : DUAL_ARM_DOF + 2] == 1)
    assert torch.all(positions[0, DUAL_ARM_DOF + 2 :] == 0)
    assert torch.all(positions[1, DUAL_ARM_DOF : DUAL_ARM_DOF + 2] == 0)
    assert torch.all(positions[1, DUAL_ARM_DOF + 2 :] == 1)

    samples = plan.diagnostics.metadata["affordance_sample"]
    for phase, physical_row, expected_side in (
        ("pickup_grasp", 0, expected_sides[0]),
        ("receive_grasp", 1, expected_sides[1]),
    ):
        sample = samples[phase]
        geometric_row = 1 - physical_row
        assert sample["validated_cache"][physical_row] == "pgi"
        assert sample["validated_cache"][geometric_row] is None
        # The forward-facing pair comes first after ranking the provider's labels.
        assert sample["candidate_ranks"][physical_row] == 0
        assert sample["candidate_ranks"][geometric_row] is None
        assert sample["valid_candidate_counts"][physical_row] == 1
        assert sample["valid_candidate_counts"][geometric_row] == 1
        assert sample["candidate_ids"][physical_row] == expected_side
        assert sample["candidate_sides"][physical_row] == expected_side
        assert sample["candidate_ids"][geometric_row] == 0
        assert sample["candidate_sides"][geometric_row] is None
        assert sample["pose_frame"] == "world"


def test_handover_holds_rows_whose_candidate_arm_is_occupied() -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = -0.8
    object_pose[:, 1, 3] = 0.2
    occupied = _held(env_mask=torch.tensor([True, False]))
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"left_arm": occupied},
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=HandOverOptions(hand_interp_steps=2),
    )
    context = _handover_context(object_pose, task)

    plan = _plan_action(action, invocation, context)

    assert plan.plan_success.tolist() == [False, True]
    trajectory = _joint_trajectory(plan)
    assert torch.allclose(
        trajectory.positions[0],
        context.robot.qpos[0].unsqueeze(0).expand(trajectory.waypoint_count, -1),
    )


def test_handover_reports_failed_semantic_waypoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = -0.8
    object_pose[:, 1, 3] = 0.2
    grasp_call_count = 0

    def resolve_grasp(
        affordance: AntipodalAffordance,
        sampled_object_pose: torch.Tensor,
        approach_direction: torch.Tensor,
        grasp_target_id: str,
        *,
        obj_longest_axis: torch.Tensor,
        is_positive_part: torch.Tensor,
        context: PlanningContext,
        sample_key: str,
        **route,
    ) -> AffordanceSample:
        nonlocal grasp_call_count
        del (
            affordance,
            approach_direction,
            grasp_target_id,
            obj_longest_axis,
            is_positive_part,
        )
        grasp_call_count += 1
        success = torch.ones(NUM_ENVS, dtype=torch.bool)
        if grasp_call_count == 2:
            success[0] = False
        return AffordanceSample(
            success=success, poses=sampled_object_pose, metadata={"key": sample_key}
        )

    warnings: list[str] = []
    action._resolve_grasp = Mock(side_effect=resolve_grasp)
    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over.logger.log_warning",
        warnings.append,
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=HandOverOptions(hand_interp_steps=2),
    )

    plan = _plan_action(action, invocation, _handover_context(object_pose))

    assert plan.plan_success.tolist() == [False, True]
    assert any(
        "waypoint 'receive_grasp'" in warning and "env_ids=[0]" in warning
        for warning in warnings
    )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("failed_phase", [1, 3])
def test_handover_reports_path_failure_between_reachable_waypoints(
    monkeypatch: pytest.MonkeyPatch,
    packed: bool,
    failed_phase: int,
) -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = -0.8
    object_pose[:, 1, 3] = 0.2
    phase_call_count = 0

    def plan_phase(
        motion_generator: MotionGenerator,
        control_part: str,
        start_qpos: torch.Tensor,
        target_poses: torch.Tensor,
        n_waypoints: int,
        motion_policy: MotionPolicy,
        interpolation_dt: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal phase_call_count
        del (
            motion_generator,
            control_part,
            target_poses,
            motion_policy,
            interpolation_dt,
        )
        phase_call_count += 1
        success = torch.ones(NUM_ENVS, dtype=torch.bool)
        if phase_call_count == failed_phase:
            success[0] = False
        trajectory = (start_qpos + 0.1).unsqueeze(1).repeat(1, n_waypoints, 1)
        return success, trajectory

    warnings: list[str] = []
    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over."
        "plan_named_arm_trajectory",
        plan_phase,
    )
    grouped = (
        _mock_packed_arm_planning(
            monkeypatch,
            generator,
            "embodichain.lab.sim.atomic_skills.primitives.hand_over",
            plan_phase,
        )
        if packed
        else None
    )
    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over.logger.log_warning",
        warnings.append,
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(
            sample_count=24, strategy="motion_gen" if packed else "ik_interp"
        ),
        skill_options=HandOverOptions(hand_interp_steps=2),
    )

    plan = _plan_action(action, invocation, _handover_context(object_pose))

    assert plan.plan_success.tolist() == [False, True]
    if packed:
        grouped.assert_called_once()
    positions = _joint_trajectory(plan).positions
    assert torch.count_nonzero(positions[0]) == 0
    assert torch.count_nonzero(positions[1, :, ARM_DOF:DUAL_ARM_DOF]) > 0
    phase_name, waypoint_name = (
        ("pickup_approach", "pickup_pre_grasp")
        if failed_phase == 1
        else ("pickup_transport", "pickup_lift")
    )
    assert any(
        f"phase '{phase_name}' failed between waypoints" in warning
        and waypoint_name in warning
        and "env_ids=[0]" in warning
        for warning in warnings
    )


@pytest.mark.parametrize("object_x", ((-0.8, -0.8), (0.8, 0.8), (-0.8, 0.8)))
@pytest.mark.parametrize("sampling_enabled", (False, True))
def test_handover_samples_both_grasps_and_selects_active_arm_metadata(
    object_x: tuple[float, float], sampling_enabled: bool
) -> None:
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = torch.tensor(object_x)
    object_pose[:, 1, 3] = 0.2
    object_pose[:, 2, 3] = 0.5
    grasp_offset = 0.02

    def candidates(
        *,
        obj_poses: torch.Tensor,
        is_positive_part: torch.Tensor,
        approach_direction: torch.Tensor,
        **_: object,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        rows = []
        rotations = _requested_grasp_rotations(approach_direction)
        for row, pose in enumerate(obj_poses):
            poses = pose.repeat(4, 1, 1)
            poses[:, :3, :3] = rotations[row]
            # A lower-cost but nonfinite pose must never displace a legal grasp.
            poses[0, 0, 3] = torch.nan
            poses[2, 1, 3] += grasp_offset
            # For this 100 mm fixture the default dead band ends 10 mm from center.
            sign = 1 if is_positive_part[row] else -1
            poses[1:3, 2, 3] += sign * 0.011
            poses[3, 2, 3] += sign * 0.009
            rows.append((poses, torch.tensor([-1.0, 0.0, 0.1, -0.5])))
        return rows

    service = _GRASP_GENERATORS[id(action)]
    service.get_valid_grasp_poses = Mock(side_effect=candidates)
    invocation = SkillInvocation(
        skill_id="hand_over",
        invocation_id="transfer",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=HandOverOptions(hand_interp_steps=2),
    )
    sampling = (
        AffordanceSamplingContext(count=NUM_ENVS, seed=7, attempt_id=2)
        if sampling_enabled
        else None
    )
    context = replace(_handover_context(object_pose), affordance_sampling=sampling)
    plan = _plan_action(action, invocation, context)

    assert plan.plan_success.all()
    metadata = plan.diagnostics.metadata["affordance_sample"]
    expected_ids = [1, 2] if sampling_enabled else [1, 1]
    pickup_parts = ["left_arm" if x < 0 else "right_arm" for x in object_x]
    receive_parts = ["right_arm" if x < 0 else "left_arm" for x in object_x]
    for name, parts in (
        ("pickup_grasp", pickup_parts),
        ("receive_grasp", receive_parts),
    ):
        sample = metadata[name]
        assert sample["key"] == f"transfer:{name}"
        assert sample["sampling"] == (None if sampling is None else sampling.metadata())
        assert sample["candidate_ids"] == expected_ids
        assert sample["valid_candidate_counts"] == [2, 2]
        assert sample["reused"] == [False, False]
        assert sample["control_parts"] == parts
        assert sample["pose_frame"] == "world"
        assert sample["success"] == [True, True]
        assert sample["env_ids"] == [0, 1]
        for row, part in enumerate(parts):
            held = plan.effect_candidates.held_object_updates[part]
            reference = torch.tensor(sample["reference_poses"][row])
            selected_pose = torch.tensor(sample["selected_poses"][row])
            # The geometric sampler reports the candidate before the planner
            # chooses its nearest parallel-jaw half turn from the initial EEF.
            planned_pose = nearest_half_turn_pose(
                selected_pose[None], torch.eye(4)[None]
            )[0]
            torch.testing.assert_close(
                planned_pose, reference @ held.object_to_eef[row]
            )

    # The selected candidates also reach the plan's actual held-object frames.
    expected_offsets = torch.tensor([0.0, grasp_offset if sampling_enabled else 0.0])
    for arm in ("left_arm", "right_arm"):
        held = plan.effect_candidates.held_object_updates[arm]
        assert held is not None
        torch.testing.assert_close(held.object_to_eef[:, 1, 3], expected_offsets)

    calls = service.get_valid_grasp_poses.call_args_list
    assert len(calls) == (4 if object_x[0] != object_x[1] else 2)
    for pickup_call, receive_call in zip(calls[::2], calls[1::2]):
        torch.testing.assert_close(
            pickup_call.kwargs["obj_longest_axis"],
            receive_call.kwargs["obj_longest_axis"],
        )
        assert torch.equal(
            pickup_call.kwargs["is_positive_part"],
            ~receive_call.kwargs["is_positive_part"],
        )

    repeated = _plan_action(action, invocation, context)
    assert repeated.diagnostics.metadata["affordance_sample"] == metadata


@pytest.mark.parametrize("empty_row", (False, True))
def test_handover_sampling_preserves_failed_rows_and_reports_reuse(
    empty_row: bool,
) -> None:
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics, _ = _handover_semantics()
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, :3, 3] = torch.tensor([-0.8, 0.2, 0.5])
    invalid = (
        (torch.empty(0, 4, 4), torch.empty(0))
        if empty_row
        else (torch.eye(4).unsqueeze(0), torch.tensor([torch.inf]))
    )

    def candidates(
        *,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
        is_positive_part: torch.Tensor,
        **_: object,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        pose = obj_poses[1:2].clone()
        pose[:, :3, :3] = _requested_grasp_rotations(approach_direction)[1:2]
        pose[:, 2, 3] += 0.04 if is_positive_part[1] else -0.04
        return [invalid, (pose, torch.zeros(1))]

    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(side_effect=candidates)
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
        motion_policy=MotionPolicy(sample_count=24),
        skill_options=HandOverOptions(hand_interp_steps=2),
    )
    context = replace(
        _handover_context(object_pose),
        affordance_sampling=AffordanceSamplingContext(count=NUM_ENVS, seed=7),
    )

    plan = _plan_action(action, invocation, context)

    assert plan.plan_success.tolist() == [False, True]
    for sample in plan.diagnostics.metadata["affordance_sample"].values():
        assert sample["candidate_ids"] == [-1, 0]
        assert sample["valid_candidate_counts"] == [0, 1]
        assert sample["unique_candidate_counts"] == [0, 1]
        assert sample["reused"] == [False, True]
        assert sample["success"] == [False, True]
        assert sample["selected_poses"][0] == torch.eye(4).tolist()
    torch.testing.assert_close(
        _joint_trajectory(plan).positions[0],
        context.robot.qpos[0].expand(_joint_trajectory(plan).waypoint_count, -1),
    )


def test_handover_requires_antipodal_affordance_and_valid_options() -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, HandOver())
    semantics = _semantics(entity_id="target")
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
    )

    with pytest.raises(ValueError, match="AntipodalAffordance"):
        _plan_action(
            action,
            invocation,
            _dual_context(
                scene=_target_scene(
                    torch.eye(4).repeat(NUM_ENVS, 1, 1),
                    timestamp=0.0,
                    version=0,
                )
            ),
        )

    with pytest.raises(ValueError, match="lift_height"):
        HandOverOptions(lift_height=float("nan"))
    with pytest.raises(ValueError, match="hand_interp_steps"):
        HandOverOptions(hand_interp_steps=0)
    with pytest.raises(ValueError, match="retreat_distance"):
        HandOverOptions(retreat_distance=float("nan"))


def test_handover_source_retreat_retraces_grasp_before_lifting() -> None:
    source = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    source[:, 1, 3] = -0.06
    source[:, 2, 3] = 0.90
    source[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    destination = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    destination[:, 2, 3] = 0.88

    waypoints = HandOver._source_retreat_waypoints(
        source,
        destination,
        source_fallback=source,
        destination_fallback=destination,
        retreat_distance=0.12,
        lift_height=0.08,
    )

    assert waypoints.shape == (NUM_ENVS, 5, 4, 4)
    expected_y = torch.full((5,), -0.06)
    expected_z = torch.tensor([0.94, 0.98, 1.02, 1.06, 1.10])
    torch.testing.assert_close(
        waypoints[:, :, 1, 3],
        expected_y.expand(NUM_ENVS, -1),
    )
    torch.testing.assert_close(
        waypoints[:, :, 2, 3],
        expected_z.expand(NUM_ENVS, -1),
    )
    torch.testing.assert_close(
        waypoints[:, :, :3, :3],
        source[:, None, :3, :3].expand(-1, 5, -1, -1),
    )


def test_handover_source_retreat_does_not_sweep_toward_receiver() -> None:
    source_exchange = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    source_exchange[:, 1, 3] = -0.06
    source_exchange[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    destination_grasp = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    source_start = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    source_start[:, 1, 3] = -0.5
    destination_start = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    destination_start[:, 1, 3] = 0.5

    waypoints = HandOver._source_retreat_waypoints(
        source_exchange,
        destination_grasp,
        source_fallback=source_start,
        destination_fallback=destination_start,
        retreat_distance=0.12,
        lift_height=0.08,
    )

    torch.testing.assert_close(
        waypoints[:, -1, :2, 3],
        torch.tensor([[0.0, -0.06]]).expand(NUM_ENVS, -1),
    )
    torch.testing.assert_close(waypoints[:, -1, 2, 3], torch.full((NUM_ENVS,), 0.20))
    torch.testing.assert_close(waypoints[:, -1, :3, :3], source_exchange[:, :3, :3])


def test_handover_rejects_link_scoped_grasp_mesh() -> None:
    action = _bind_action(_dual_motion_generator(), HandOver())
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(mesh_scope="link"),
        geometry={},
        entity_id="handover_object",
    )
    invocation = SkillInvocation(
        skill_id="hand_over",
        goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
        binding=_dual_binding(action, "source", "destination"),
    )

    with pytest.raises(ValueError, match="whole-object geometry"):
        _plan_action(
            action,
            invocation,
            _handover_context(torch.eye(4).repeat(NUM_ENVS, 1, 1)),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"retreat_distance": float("nan")},
        {"retreat_distance": True},
        {"retreat_steps": 2.5},
        {"release_steps": float("nan")},
        {"middle_empty_ratio": 1.0},
    ],
)
def test_coordinated_pick_rejects_nonfinite_or_nonintegral_options(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        CoordinatedPickmentOptions(**kwargs)


@pytest.mark.parametrize(
    ("hold_steps", "expected_segments"),
    (
        (0, ("approach", "close", "lift", "move")),
        (2, ("approach", "close", "lift", "move", "hold")),
    ),
)
def test_coordinated_pick_returns_full_dof_plan_and_omits_empty_hold(
    hold_steps: int,
    expected_segments: tuple[str, ...],
) -> None:
    generator = _dual_motion_generator()
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4,
                hold_steps=hold_steps,
                object_motion_keyframes=3,
            ),
        ),
    )
    affordance = AntipodalAffordance()
    _stub_dual_arm_grasp_poses(action)
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="coordinated-object",
        entity_id="coordinated_object",
    )
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=semantics,
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )
    context = _dual_context()

    request = action.resolve_request(invocation)
    plan = action.plan(request, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    assert plan.plan_success.tolist() == [True, True]
    assert _joint_trajectory(plan).positions.shape == (
        NUM_ENVS,
        30,
        DUAL_ROBOT_DOF,
    )
    left_held = projected.get_held_object("left_arm")
    right_held = projected.get_held_object("right_arm")
    assert isinstance(left_held, HeldObjectState)
    assert isinstance(right_held, HeldObjectState)
    assert left_held.semantics is right_held.semantics
    assert left_held.semantics is not semantics
    assert plan.commands.frame_count == 30
    assert {target.target_id for target in plan.commands.targets} == {
        "left_arm",
        "left_hand",
        "right_arm",
        "right_hand",
    }
    assert plan.scene_dependencies == ()
    assert tuple(segment.name for segment in plan.segments) == expected_segments
    assert plan.segments[0].start == 0
    assert all(
        previous.stop == current.start
        for previous, current in zip(plan.segments, plan.segments[1:])
    )
    assert plan.segments[-1].stop == plan.commands.frame_count


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resume_held": 1},
        {"resume_held": True, "object_initial_pose": torch.eye(4)},
        {"object_target_pose": torch.eye(4).repeat(NUM_ENVS, 2, 1, 1)},
    ],
)
def test_coordinated_pick_validates_explicit_resume_contract(
    kwargs: dict[str, object],
) -> None:
    values = {"object_target_pose": torch.eye(4), **kwargs}
    with pytest.raises((TypeError, ValueError)):
        CoordinatedPickGoal(_semantics(entity_id="tray"), **values)


@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize(
    ("left_dtype", "right_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.float32, torch.float64),
        (torch.float64, torch.float32),
    ],
)
def test_coordinated_pick_resumes_two_grasps_through_waypoints(
    release: bool, left_dtype: torch.dtype, right_dtype: torch.dtype
) -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, CoordinatedPickment())
    # These transforms are deliberately different: transport must retain both.
    left_relation = torch.eye(4, dtype=left_dtype).repeat(NUM_ENVS, 1, 1)
    right_relation = left_relation.to(dtype=right_dtype).clone()
    left_relation[:, 0, 3] = -0.2
    right_relation[:, 0, 3] = 0.2
    initial = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    initial[:, 1, 3] = 0.1
    semantics = _semantics(entity_id="tray")
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={
            "left_arm": HeldObjectState(
                semantics, left_relation, initial.to(left_relation) @ left_relation
            ),
            "right_arm": HeldObjectState(
                semantics, right_relation, initial.to(right_relation) @ right_relation
            ),
        },
    )

    def observed_fk(*, qpos, name, to_matrix, env_ids):
        relation = left_relation if name == "left_arm" else right_relation
        return initial.to(relation) @ relation

    generator.robot.compute_fk.side_effect = observed_fk
    action._resolve_dual_arm_grasp_poses = Mock(
        side_effect=AssertionError("must not resample held grasps")
    )
    waypoints = initial[:, None].repeat(1, 2, 1, 1)
    waypoints[:, 0, 2, 3] = 0.3
    waypoints[:, 1, 1, 3] = 0.4
    options = CoordinatedPickmentOptions(
        hold_steps=2, release=release, release_steps=4, retreat_steps=4
    )
    invocation = SkillInvocation(
        skill_id=action.skill_id,
        goal=CoordinatedPickGoal(semantics, waypoints, resume_held=True),
        binding=_dual_binding(action, "left", "right"),
        skill_options=options,
        motion_policy=MotionPolicy(sample_count=40),
    )
    from embodichain.lab.sim.atomic_skills import prepare_grasp_request

    context = _dual_context(task)
    request = action.resolve_request(invocation)
    assert prepare_grasp_request(request, {}, context, require_all_hands=True) == {}
    plan = action.plan(request, context)
    assert plan.plan_success.tolist() == [True, True]
    assert [segment.name for segment in plan.segments] == (
        ["move", "hold", "release", "retreat"] if release else ["move", "hold"]
    )
    assert plan.commands.frame_count == 40
    assert (
        plan.scene_dependencies == ()
    )  # no stale scene pose needed for the held object
    move = plan.segment("move")
    assert torch.all(
        _joint_trajectory(plan).positions[:, : move.stop, DUAL_ARM_DOF:] == 1.0
    )
    dense_calls = generator.robot.compute_batch_ik.call_args_list
    for call, relation in zip(dense_calls, (left_relation, right_relation)):
        poses = call.kwargs["pose"]
        # The shared object follows each requested waypoint in order, for both hands.
        torch.testing.assert_close(poses[:, 0], initial @ relation.to(initial))
        torch.testing.assert_close(
            poses[:, move.stop // 2 - 1], waypoints[:, 0] @ relation.to(waypoints)
        )
        torch.testing.assert_close(
            poses[:, -1], waypoints[:, -1] @ relation.to(waypoints)
        )
    projected = plan.expected_effects.apply(context.task, plan.plan_success)
    for key, relation in (("left_arm", left_relation), ("right_arm", right_relation)):
        held = projected.get_held_object(key)
        if release:
            assert held is None
            assert torch.all(
                _joint_trajectory(plan).positions[:, -1, DUAL_ARM_DOF:] == 0.0
            )
        else:
            assert held is not None
            torch.testing.assert_close(held.object_to_eef, relation)
            torch.testing.assert_close(
                held.grasp_xpos,
                (waypoints[:, -1] @ relation.to(waypoints)).to(held.grasp_xpos),
            )
        torch.testing.assert_close(context.get_held_object(key).object_to_eef, relation)


@pytest.mark.parametrize(
    "failure",
    ["missing", "other_object", "third_holder", "inactive", "inconsistent", "ik"],
)
def test_coordinated_pick_resume_rejects_invalid_hold_without_regrasp(
    failure: str,
) -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, CoordinatedPickment())
    semantics = _semantics(entity_id="tray")
    right = _held(semantics)
    held = {"left_arm": _held(semantics), "right_arm": right}
    if failure == "missing":
        del held["right_arm"]
    elif failure == "other_object":
        held["right_arm"] = _held(_semantics(entity_id="other_tray"))
    elif failure == "third_holder":
        held["third_arm"] = _held(semantics)
    elif failure == "inactive":
        held["right_arm"] = replace(right, env_mask=torch.tensor([True, False]))
    elif failure == "inconsistent":
        relation = right.object_to_eef.clone()
        relation[1, 0, 3] = 0.1
        held["right_arm"] = replace(right, object_to_eef=relation)
    elif failure == "ik":
        original = generator.robot.compute_ik.side_effect

        def fail_row(**kwargs):
            valid, qpos = original(**kwargs)
            valid[1] = False
            return valid, qpos

        generator.robot.compute_ik.side_effect = fail_row
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects=held)
    context = _dual_context(task)
    action._resolve_dual_arm_grasp_poses = Mock(
        side_effect=AssertionError("must not resample held grasps")
    )
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=CoordinatedPickGoal(semantics, torch.eye(4), resume_held=True),
            binding=_dual_binding(action, "left", "right"),
            skill_options=CoordinatedPickmentOptions(
                release=True, hold_steps=0, release_steps=4, retreat_steps=4
            ),
            motion_policy=MotionPolicy(sample_count=30),
        ),
        context,
    )
    expected = (
        [True, False]
        if failure in {"inactive", "inconsistent", "ik"}
        else [False, False]
    )
    assert plan.plan_success.tolist() == expected
    failed = ~plan.plan_success
    positions = _joint_trajectory(plan).positions
    torch.testing.assert_close(
        positions[failed],
        context.robot.qpos[failed, None].expand(-1, positions.shape[1], -1),
    )
    assert all(not frame.active_mask[failed].any() for frame in plan.commands.frames)
    projected = plan.expected_effects.apply(task, plan.plan_success)
    # Failed rows keep their original attachment even when successful rows release.
    for key in ("left_arm", "right_arm"):
        before, after = task.get_held_object(key), projected.get_held_object(key)
        torch.testing.assert_close(
            projected.held_object_mask(key)[failed], task.held_object_mask(key)[failed]
        )
        if before is not None and before.env_mask[failed].any():
            assert after is not None
            torch.testing.assert_close(
                after.object_to_eef[failed], before.object_to_eef[failed]
            )


def test_coordinated_pick_default_requires_free_participants() -> None:
    action = _bind_action(_dual_motion_generator(), CoordinatedPickment())
    semantics = _semantics(entity_id="tray")
    action._resolve_dual_arm_grasp_poses = Mock(
        side_effect=AssertionError("occupied hands must not sample")
    )
    task = TaskState(
        batch_size=NUM_ENVS, device="cpu", held_objects={"left_arm": _held(semantics)}
    )
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=CoordinatedPickGoal(semantics, torch.eye(4)),
            binding=_dual_binding(action, "left", "right"),
        ),
        _dual_context(task),
    )
    assert not plan.plan_success.any()


@pytest.mark.parametrize("occupied_key", ["left_arm", "right_arm"])
@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("same_object", [False, True])
def test_coordinated_pick_mixed_occupancy_returns_applicable_effects(
    occupied_key: str, release: bool, same_object: bool
) -> None:
    action = _bind_action(_dual_motion_generator(), CoordinatedPickment())
    _stub_dual_arm_grasp_poses(action)
    semantics = replace(_semantics(entity_id="tray"), affordance=AntipodalAffordance())
    retained = _held(
        semantics if same_object else _semantics(entity_id="cup"),
        env_mask=torch.tensor([False, True]),
    )
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={occupied_key: retained},
    )
    context = _dual_context(task)
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=CoordinatedPickGoal(semantics, torch.eye(4), torch.eye(4)),
            binding=_dual_binding(action, "left", "right"),
            skill_options=CoordinatedPickmentOptions(
                release=release,
                hand_interp_steps=4,
                hold_steps=0,
                release_steps=4,
                retreat_steps=4,
            ),
            motion_policy=MotionPolicy(sample_count=40),
        ),
        context,
    )
    # One identity per resource can represent a released pickup or the same
    # object across rows, but cannot retain a tray beside a different held cup.
    accepts_free_row = release or same_object
    assert plan.plan_success.tolist() == [accepts_free_row, False]
    projected = plan.expected_effects.apply(task, plan.plan_success)
    kept = projected.get_held_object(occupied_key)
    assert kept is not None
    assert kept.semantics.entity_id == retained.semantics.entity_id
    torch.testing.assert_close(kept.object_to_eef[1], retained.object_to_eef[1])
    for key in ("left_arm", "right_arm"):
        assert projected.held_object_mask(key).tolist() == [
            accepts_free_row and not release,
            key == occupied_key,
        ]
    failed = ~plan.plan_success
    positions = _joint_trajectory(plan).positions
    torch.testing.assert_close(
        positions[failed],
        context.robot.qpos[failed, None].expand(-1, positions.shape[1], -1),
    )
    assert all(not frame.active_mask[failed].any() for frame in plan.commands.frames)
    torch.testing.assert_close(
        task.held_object_mask(occupied_key), torch.tensor([False, True])
    )


@pytest.mark.parametrize("difference", ["tcp", "surfaces", "unknown_provider"])
def test_coordinated_pick_rejects_unequal_physical_paired_queries(
    monkeypatch, difference
):
    """Equal model labels and widths cannot authorize reusing the left hand TCP."""
    from embodichain.toolkits.graspkit.pg_grasp import (
        AntipodalGraspPoseGenerator,
        FixedGripperCollisionGeometry,
    )

    def sampler(right):
        tcp = torch.eye(4)
        points = torch.zeros(1, 3)
        if right and difference == "tcp":
            tcp[0, 3] = 0.1
        if right and difference == "surfaces":
            points[0, 0] = 0.1
        native = AntipodalGraspPoseGenerator(
            validated_labels=Mock(),
            model_id="test_parallel_jaw",
            min_opening_width=0.001,
            max_opening_width=0.1,
            collision_geometry=FixedGripperCollisionGeometry(
                points, {"grasp_from_tcp": tcp.tolist()}
            ),
        )

        if not right:
            return native

        # A custom paired provider supplies its own query and geometry identity.
        class PairedFixture(_StubGraspPoseGenerator):
            @property
            def paired_query_key(self):
                return native.paired_query_key

        return PairedFixture()

    left, right = (
        (_StubGraspPoseGenerator(), _StubGraspPoseGenerator())
        if difference == "unknown_provider"
        else (sampler(False), sampler(True))
    )
    assert left.gripper_data == right.gripper_data
    left.get_dual_arm_valid_grasp_poses = Mock()
    action = _bind_action(_dual_motion_generator(), CoordinatedPickment())
    monkeypatch.setattr(
        action.planning_services,
        "grasp_pose_generator",
        Mock(side_effect=[left, right]),
    )
    with pytest.raises(ValueError, match="geometry and TCP mappings"):
        action._resolve_dual_arm_grasp_poses(
            ObjectSemantics(
                affordance=AntipodalAffordance(), geometry={}, entity_id="object"
            ),
            torch.eye(4).repeat(NUM_ENVS, 1, 1),
            torch.eye(4).repeat(NUM_ENVS, 1, 1),
            CoordinatedPickmentOptions(),
            "left_hand",
            "right_hand",
            torch.zeros(NUM_ENVS, ARM_DOF),
            torch.zeros(NUM_ENVS, ARM_DOF),
            "left_arm",
            "right_arm",
            torch.arange(NUM_ENVS),
        )
    left.get_dual_arm_valid_grasp_poses.assert_not_called()


def test_coordinated_pick_rejects_link_scoped_grasp_mesh() -> None:
    action = _bind_action(_dual_motion_generator(), CoordinatedPickment())
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(mesh_scope="link"),
        geometry={},
        entity_id="partial_object",
    )

    with pytest.raises(ValueError, match="whole-object geometry"):
        action._resolve_dual_arm_grasp_poses(
            semantics,
            torch.eye(4).repeat(NUM_ENVS, 1, 1),
            torch.eye(4).repeat(NUM_ENVS, 1, 1),
            CoordinatedPickmentOptions(),
            "left_hand",
            "right_hand",
            torch.zeros(NUM_ENVS, ARM_DOF),
            torch.zeros(NUM_ENVS, ARM_DOF),
            "left_arm",
            "right_arm",
            torch.arange(NUM_ENVS),
        )


def test_coordinated_pick_implicit_initial_pose_uses_scene_snapshot() -> None:
    generator = _dual_motion_generator()
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4,
                hold_steps=2,
                object_motion_keyframes=3,
            ),
        ),
    )
    affordance = AntipodalAffordance()
    _stub_dual_arm_grasp_poses(action)
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        label="snapshot-coordinated-object",
        entity_id="target",
    )
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, :3, :3] = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    )
    object_pose[:, 1, 3] = torch.tensor([0.2, 0.4])
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=semantics,
            object_target_pose=object_pose,
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )
    context = _dual_context(scene=_target_scene(object_pose, timestamp=0.0, version=0))

    request = action.resolve_request(invocation)
    plan = action.plan(request, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    sampled_pose = _GRASP_GENERATORS[
        id(action)
    ].get_dual_arm_valid_grasp_poses.call_args.kwargs["obj_poses"]
    assert torch.equal(sampled_pose, object_pose)
    assert plan.scene_dependencies == ("target",)
    assert plan.scene_dependency_monitor_until == {
        "target": math.ceil(plan.segment("approach").stop / 2)
    }
    left_held = projected.get_held_object("left_arm")
    right_held = projected.get_held_object("right_arm")
    assert left_held is not None and right_held is not None
    assert left_held.semantics is right_held.semantics
    assert torch.allclose(left_held.object_to_eef, pose_inv(object_pose))
    assert torch.allclose(right_held.object_to_eef, pose_inv(object_pose))


@pytest.mark.parametrize(
    ("service", "partition"),
    [
        ("geometric", "preferred"),
        ("physical", "preferred"),
        ("paired", "preferred"),
        ("physical", "outermost"),
    ],
)
def test_coordinated_pick_selects_reachable_candidate_over_lower_cost(
    monkeypatch: pytest.MonkeyPatch,
    service: str,
    partition: str,
) -> None:
    monkeypatch.setattr(
        CoordinatedPickment,
        "_candidate_middle_empty_ratios",
        staticmethod(lambda *args, **kwargs: (0.3, 0.7, 0.5)),
    )
    generator = _dual_motion_generator()
    original_batch_ik = generator.robot.compute_batch_ik.side_effect

    def reject_distant_candidate(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        success, qpos = original_batch_ik(
            pose=pose,
            name=name,
            joint_seed=joint_seed,
            **kwargs,
        )
        return success & (pose[..., 0, 3].abs() < 1.0), qpos

    generator.robot.compute_batch_ik.side_effect = reject_distant_candidate
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4,
                hold_steps=2,
                object_motion_keyframes=3,
                release_clearance=0.005 if service != "geometric" else None,
                partition_order=partition,
            ),
        ),
    )
    reachable = torch.eye(4, dtype=torch.float32)
    reachable[:3, 1:3] *= -1
    distant = reachable.clone()
    distant[0, 3] = 5.0
    candidates = torch.stack((distant, reachable))
    arm_result = {
        "is_success": True,
        "grasp_poses": candidates,
        "open_lengths": torch.zeros(2),
        "total_cost": torch.tensor([0.0, 1.0]),
    }
    _GRASP_GENERATORS[id(action)].get_dual_arm_valid_grasp_poses = Mock(
        return_value=[
            {"left": arm_result, "right": arm_result} for _ in range(NUM_ENVS)
        ]
    )
    expected_right = reachable
    if service != "geometric":
        calls = []
        # This provider ranks a reachable, backward-facing TCP first.
        candidates = torch.cat((torch.eye(4)[None], candidates))
        order = torch.arange(3).expand(NUM_ENVS, -1)
        if service == "paired":
            # Opposite current wrist rolls require different choices for each hand.
            expected_right = reachable.clone()
            expected_right[:3, :2] *= -1
            candidates = torch.cat((candidates, expected_right.unsqueeze(0)))
            order = torch.tensor([[0, -1], [1, -1], [2, 3]]).expand(NUM_ENVS, -1, -1)

            def fk(qpos, name, **kwargs):
                pose = expected_right if name == "right_arm" else reachable
                return pose.expand(len(qpos), -1, -1)

            generator.robot.compute_fk.side_effect = fk

        def labels(
            vertices,
            triangles,
            attrs,
            poses,
            direction,
            *,
            axis,
            positive,
            middle_gap,
            release_clearance=None,
        ):
            assert release_clearance == 0.005
            calls.append((positive, middle_gap))
            return candidates, order, "tray"

        _GRASP_GENERATORS[id(action)].validated_labels = labels
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=ObjectSemantics(
                affordance=AntipodalAffordance(),
                geometry={},
                label="tray",
                entity_id="tray",
            ),
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )
    context = _dual_context()

    plan = _plan_action(action, invocation, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    assert plan.plan_success.tolist() == [True, True]
    if service != "geometric":
        assert [side for side, _ in calls] == [False, True]
        # The first partition tried: the fitted one, or the widest middle gap.
        assert calls[0][1] == calls[1][1] == (0.7 if partition == "outermost" else 0.3)
        _GRASP_GENERATORS[id(action)].get_dual_arm_valid_grasp_poses.assert_not_called()
    # Both arms screen candidates and then project every lift/move sample back
    # onto the shared-object closed-chain constraint.
    assert generator.robot.compute_batch_ik.call_count == 14
    left_held = projected.get_held_object("left_arm")
    right_held = projected.get_held_object("right_arm")
    assert left_held is not None and right_held is not None
    torch.testing.assert_close(
        left_held.grasp_xpos,
        reachable.expand(NUM_ENVS, -1, -1),
    )
    torch.testing.assert_close(
        right_held.grasp_xpos,
        expected_right.expand(NUM_ENVS, -1, -1),
    )


@pytest.mark.parametrize(
    ("right_alternate", "retry_row_active"),
    [(True, True), (False, True), (True, False)],
)
def test_coordinated_pick_retries_tested_pair_on_dense_path_failure(
    right_alternate: bool,
    retry_row_active: bool,
) -> None:
    generator = _dual_motion_generator()
    original = generator.robot.compute_batch_ik.side_effect
    left_lift_sides = []

    def dense_ik(pose, name, joint_seed, **kwargs):
        assert kwargs["env_ids"].tolist() == [1, 0]
        valid, qpos = original(pose=pose, name=name, joint_seed=joint_seed, **kwargs)
        # Each nominal arm passes every screening waypoint and fails only inside
        # the actual lift of row 1. Both wrists must turn for that row to finish.
        if "continuous" in kwargs:
            z = pose[1, :, 2, 3]
            if name == "left_arm" and z[-1] > z[0]:
                left_lift_sides.append(int(pose[1, 0, 0, 0] < 0))
            valid[1] &= ~((z > 0.001) & (z < 0.05) & (pose[1, :, 0, 0] > 0))
            qpos[..., 0] = 0.01 * pose[..., 0, 0]
        return valid, qpos

    generator.robot.compute_batch_ik.side_effect = dense_ik
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4, hold_steps=2, object_motion_keyframes=3
            )
        ),
    )
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[:, :3, 1:3] *= -1
    poses[1, :3, :2] *= -1

    def labels(*args, positive, **kwargs):
        order = torch.tensor([[[0, 1]], [[0, 1]]])
        if positive and not right_alternate:
            order[1, 0, 1] = -1
        return poses, order, "tray"

    _GRASP_GENERATORS[id(action)].validated_labels = labels
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=ObjectSemantics(
                affordance=AntipodalAffordance(), geometry={}, entity_id="tray"
            ),
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )
    context = replace(
        _dual_context(),
        env_ids=torch.tensor([1, 0]),
        planning_mask=None if retry_row_active else torch.tensor([True, False]),
    )
    plan = _plan_action(action, invocation, context)
    restored = right_alternate and retry_row_active
    assert plan.plan_success.tolist() == [True, restored]
    if retry_row_active:
        assert 1 in left_lift_sides
    else:
        assert left_lift_sides == [0]  # No additional full plan for a masked row.
    samples = plan.diagnostics.metadata["affordance_sample"]
    trajectory = _joint_trajectory(plan).positions
    expected = [0, 1 if restored else -1]
    for role, joint in (("left", 0), ("right", ARM_DOF)):
        assert samples[role]["candidate_ids"] == expected
        assert samples[role]["candidate_sides"] == expected
        torch.testing.assert_close(
            trajectory[:, plan.segment("lift").stop - 1, joint],
            torch.tensor([0.01, -0.01 if restored else 0.0]),
        )
        if restored:
            held = plan.expected_effects.apply(
                context.task, plan.plan_success
            ).get_held_object(role + "_arm")
            torch.testing.assert_close(held.grasp_xpos, poses)
            torch.testing.assert_close(
                torch.tensor(samples[role]["selected_poses"]), poses
            )


def test_coordinated_pick_canonicalizes_parallel_jaw_half_turn() -> None:
    """A sampled wrist-roll equivalent must not make a top grasp unreachable."""
    generator = _dual_motion_generator()
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4,
                hold_steps=2,
                object_motion_keyframes=3,
            ),
        ),
    )
    half_turn = torch.eye(4, dtype=torch.float32)
    half_turn[0, 0] = -1.0
    half_turn[1, 1] = -1.0
    arm_result = {
        "is_success": True,
        "grasp_poses": half_turn.unsqueeze(0),
        "open_lengths": torch.zeros(1),
        "total_cost": torch.zeros(1),
    }
    _GRASP_GENERATORS[id(action)].get_dual_arm_valid_grasp_poses = Mock(
        return_value=[
            {"left": arm_result, "right": arm_result} for _ in range(NUM_ENVS)
        ]
    )
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=ObjectSemantics(
                affordance=AntipodalAffordance(),
                geometry={},
                label="tray",
                entity_id="tray",
            ),
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )

    plan = _plan_action(action, invocation, _dual_context())
    projected = plan.expected_effects.apply(
        TaskState.empty(NUM_ENVS, "cpu"),
        plan.plan_success,
    )

    assert plan.success_all
    left_held = projected.get_held_object("left_arm")
    right_held = projected.get_held_object("right_arm")
    assert left_held is not None and right_held is not None
    identity = torch.eye(4).expand(NUM_ENVS, -1, -1)
    torch.testing.assert_close(left_held.grasp_xpos, identity)
    torch.testing.assert_close(right_held.grasp_xpos, identity)


def test_coordinated_pick_searches_geometry_adaptive_partitions() -> None:
    """The Atomic Skill, not its caller, recovers a blocked tray partition."""
    generator = _dual_motion_generator()
    action = _bind_action(generator, CoordinatedPickment())
    vertices = torch.tensor(
        [
            [-0.2, -0.1, -0.02],
            [-0.2, -0.1, 0.02],
            [-0.2, 0.1, -0.02],
            [-0.2, 0.1, 0.02],
            [0.2, -0.1, -0.02],
            [0.2, -0.1, 0.02],
            [0.2, 0.1, -0.02],
            [0.2, 0.1, 0.02],
        ],
        dtype=torch.float32,
    )
    triangles = torch.tensor(
        [[0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]],
        dtype=torch.long,
    )
    sampled_ratios: list[float] = []

    def sample_with_blocked_preferred_partition(
        *,
        obj_poses: torch.Tensor,
        middle_empty_ratio: float,
        **_kwargs: object,
    ) -> list[dict[str, dict[str, object]] | None]:
        sampled_ratios.append(middle_empty_ratio)
        if len(sampled_ratios) == 1:
            return [None for _ in range(obj_poses.shape[0])]
        arm = {
            "is_success": True,
            "grasp_poses": torch.eye(4, dtype=torch.float32).unsqueeze(0),
            "open_lengths": torch.tensor([0.0], dtype=torch.float32),
            "total_cost": torch.tensor([0.0], dtype=torch.float32),
        }
        return [{"left": arm, "right": arm} for _ in range(obj_poses.shape[0])]

    _GRASP_GENERATORS[id(action)].get_dual_arm_valid_grasp_poses = Mock(
        side_effect=sample_with_blocked_preferred_partition
    )
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=ObjectSemantics(
                affordance=AntipodalAffordance(
                    mesh_vertices=vertices,
                    mesh_triangles=triangles,
                ),
                geometry={},
                label="tray",
                entity_id="tray",
            ),
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )

    plan = _plan_action(action, invocation, _dual_context())

    assert plan.plan_success.tolist() == [True, True]
    assert len(sampled_ratios) == 2
    assert sampled_ratios[0] != pytest.approx(0.4)
    assert sampled_ratios[1] == pytest.approx(0.4)


def test_coordinated_pick_keeps_axis_aligned_partition_for_rotated_object() -> None:
    """A rotated tray retains a geometry-only end-grasp partition fallback."""
    vertices = torch.tensor(
        [
            [-0.2, -0.1, -0.02],
            [-0.2, -0.1, 0.02],
            [-0.2, 0.1, -0.02],
            [-0.2, 0.1, 0.02],
            [0.2, -0.1, -0.02],
            [0.2, -0.1, 0.02],
            [0.2, 0.1, -0.02],
            [0.2, 0.1, 0.02],
        ],
        dtype=torch.float32,
    )
    angle = torch.tensor(torch.pi / 6.0)
    pose = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    pose[0, 0, 0] = torch.cos(angle)
    pose[0, 0, 1] = -torch.sin(angle)
    pose[0, 1, 0] = torch.sin(angle)
    pose[0, 1, 1] = torch.cos(angle)

    ratios = CoordinatedPickment._candidate_middle_empty_ratios(
        AntipodalAffordance(
            mesh_vertices=vertices,
            mesh_triangles=torch.tensor(
                [[0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]],
                dtype=torch.long,
            ),
        ),
        pose,
        torch.tensor([1.0, 0.0, 0.0]),
        base_ratio=0.4,
    )

    assert len(ratios) == 5
    assert ratios[0] < ratios[1]
    assert ratios[1] == pytest.approx(0.6)
    assert ratios[2] == pytest.approx(0.4)


def test_coordinated_pick_can_release_both_hands_and_retreat() -> None:
    generator = _dual_motion_generator()
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4,
                hold_steps=2,
                release=True,
                release_steps=4,
                retreat_steps=5,
                object_motion_keyframes=3,
            ),
        ),
    )
    _stub_dual_arm_grasp_poses(action)
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(),
        geometry={},
        label="shared-tray",
        entity_id="tray",
    )
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=semantics,
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=50),
    )
    context = _dual_context()

    plan = _plan_action(action, invocation, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    assert plan.plan_success.tolist() == [True, True]
    assert plan.commands.frame_count == 50
    assert tuple(segment.name for segment in plan.segments) == (
        "approach",
        "close",
        "lift",
        "move",
        "hold",
        "release",
        "retreat",
    )
    assert torch.all(_joint_trajectory(plan).positions[:, -1, DUAL_ARM_DOF:] == 0.0)
    assert projected.get_held_object("left_arm") is None
    assert projected.get_held_object("right_arm") is None


def test_assemble_place_uses_explicit_base_snapshot() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, Place())
    relative_pose = torch.eye(4)
    relative_pose[2, 3] = 0.05
    affordance = AssembleAffordance(
        assemble_to_base_pose=relative_pose,
    )
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": _held(_semantics(entity_id="assemble_object"))},
    )
    base_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    base_pose[:, 0, 3] = torch.tensor([0.2, 0.4])
    context = _context(
        task,
        scene=SceneSnapshot(
            timestamp=0.0,
            version=0,
            entities={"base": EntityState(base_pose)},
        ),
    )

    request = action.resolve_request(
        _invocation(
            action,
            AssembleGoal(
                affordance=affordance,
                base_pose=SceneEntityPose("base"),
            ),
        )
    )
    plan = action.plan(request, context)

    assert plan.plan_success.all()
    assert plan.scene_dependencies == ("base",)


def test_assemble_goal_requires_snapshot_base_pose() -> None:
    with pytest.raises(TypeError, match="base_pose"):
        AssembleGoal(affordance=AssembleAffordance())  # type: ignore[call-arg]


def test_coordinated_pick_holds_only_environment_with_ik_failure() -> None:
    generator = _dual_motion_generator()
    original_compute_ik = generator.robot.compute_ik.side_effect

    def fail_second_environment(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        success, qpos = original_compute_ik(
            pose=pose,
            name=name,
            joint_seed=joint_seed,
            **kwargs,
        )
        if name == "right_arm" and float(pose[1, 0, 3]) > 0.15:
            success = success.clone()
            success[1] = False
        return success, qpos

    generator.robot.compute_ik.side_effect = fail_second_environment
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4,
                hold_steps=2,
                object_motion_keyframes=3,
            ),
        ),
    )
    target_pose = torch.eye(4)
    target_pose[0, 3] = 0.3
    affordance = AntipodalAffordance()
    _stub_dual_arm_grasp_poses(action)
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=ObjectSemantics(
                affordance=affordance,
                geometry={},
                entity_id="tray",
                label="tray",
            ),
            object_target_pose=target_pose,
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )
    context = _dual_context()

    plan = _plan_action(action, invocation, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    assert plan.plan_success.tolist() == [True, False]
    trajectory = _joint_trajectory(plan)
    assert not torch.allclose(trajectory.positions[0], context.robot.qpos[0])
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).repeat(30, 1),
    )
    assert all(not frame.active_mask[1].item() for frame in plan.commands.frames)
    left_held = projected.get_held_object("left_arm")
    right_held = projected.get_held_object("right_arm")
    assert left_held is not None and right_held is not None
    assert left_held.semantics is right_held.semantics
    assert left_held.env_mask.tolist() == [True, False]
    assert right_held.env_mask.tolist() == [True, False]


def test_coordinated_pick_holds_environment_with_dense_ik_joint_jump() -> None:
    generator = _dual_motion_generator()
    generator.robot.get_solver.return_value.supports_continuous_batch_ik = True
    original_compute_batch_ik = generator.robot.compute_batch_ik.side_effect
    excessive_joint_step = 2.0

    def inject_dense_joint_jump(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        success, qpos = original_compute_batch_ik(
            pose=pose,
            name=name,
            joint_seed=joint_seed,
            **kwargs,
        )
        if name == "left_arm" and pose.shape[1] > 1:
            qpos = qpos.clone()
            qpos[1, pose.shape[1] // 2] += excessive_joint_step
        return success, qpos

    generator.robot.compute_batch_ik.side_effect = inject_dense_joint_jump
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4,
                hold_steps=2,
                object_motion_keyframes=3,
            ),
        ),
    )
    _stub_dual_arm_grasp_poses(action)
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=ObjectSemantics(
                affordance=AntipodalAffordance(),
                geometry={},
                entity_id="tray",
                label="tray",
            ),
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )
    context = _dual_context()

    plan = _plan_action(action, invocation, context)

    assert plan.plan_success.tolist() == [True, False]
    trajectory = _joint_trajectory(plan)
    assert not torch.allclose(trajectory.positions[0], context.robot.qpos[0])
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).repeat(30, 1),
    )
    assert all(not frame.active_mask[1].item() for frame in plan.commands.frames)
    assert any(
        call.kwargs.get("continuous") is True
        for call in generator.robot.compute_batch_ik.call_args_list
    )


def test_coordinated_calibrated_handles_require_distinct_rigid_frames() -> None:
    pair = torch.eye(4).repeat(2, 1, 1)
    with pytest.raises(ValueError, match="distinct"):
        CoordinatedPickmentOptions(paired_object_to_eef=pair)
    pair[1, 1, 3] = 0.2
    options = CoordinatedPickmentOptions(paired_object_to_eef=pair)
    pair[1, 1, 3] = 0
    assert options.paired_object_to_eef[1, 1, 3].item() == pytest.approx(0.2)


def test_coordinated_pick_fails_when_affordance_has_no_grasp() -> None:
    generator = _dual_motion_generator()
    action = _bind_action(
        generator,
        CoordinatedPickment(
            default_options=CoordinatedPickmentOptions(
                hand_interp_steps=4,
                hold_steps=2,
                object_motion_keyframes=3,
            ),
        ),
    )
    affordance = AntipodalAffordance()
    _GRASP_GENERATORS[id(action)].get_dual_arm_valid_grasp_poses = Mock(
        return_value=[
            None,
            {
                "left": {
                    "is_success": False,
                    "grasp_poses": torch.eye(4, dtype=torch.float32),
                    "open_lengths": torch.tensor([0.0], dtype=torch.float32),
                    "total_cost": torch.tensor([torch.inf], dtype=torch.float32),
                },
                "right": {
                    "is_success": True,
                    "grasp_poses": torch.eye(4, dtype=torch.float32).unsqueeze(0),
                    "open_lengths": torch.tensor([0.0], dtype=torch.float32),
                    "total_cost": torch.tensor([0.0], dtype=torch.float32),
                },
            },
        ]
    )
    semantics = ObjectSemantics(
        affordance=affordance,
        geometry={},
        entity_id="object",
        label="object",
    )
    invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=semantics,
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "left", "right"),
        motion_policy=MotionPolicy(sample_count=30),
    )

    plan = _plan_action(action, invocation, _dual_context())

    assert plan.plan_success.tolist() == [False, False]
    assert plan.commands.frame_count == 0
    assert _joint_trajectory(plan).positions.shape == (
        NUM_ENVS,
        0,
        DUAL_ROBOT_DOF,
    )


@pytest.mark.parametrize(
    ("release", "hold_steps", "expected_segments"),
    (
        (False, 0, ("approach", "retreat")),
        (True, 3, ("approach", "hold", "release", "retreat")),
    ),
)
@pytest.mark.parametrize(
    "planner_type,packed",
    [("stub", False), ("curobo", False), ("stub", True), ("toppra", "sequential")],
)
def test_coordinated_placement_projects_effects_and_omits_empty_segments(
    release: bool,
    hold_steps: int,
    expected_segments: tuple[str, ...],
    planner_type: str,
    packed: bool | str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _dual_motion_generator()
    generator.planner.cfg.planner_type = planner_type
    grouped = None
    if packed:
        from embodichain.lab.sim.atomic_skills.primitives._helpers import (
            plan_named_arm_trajectory,
        )

        def independent_plan(motion_generator, part, start, poses, count, policy, dt):
            return plan_named_arm_trajectory(
                motion_generator,
                part,
                start,
                poses,
                count,
                replace(policy, strategy="ik_interp", plan_opts=None),
                dt,
            )

        monkeypatch.setattr(
            "embodichain.lab.sim.atomic_skills.primitives.coordinated_placement."
            "plan_named_arm_trajectory",
            independent_plan,
        )
        grouped = _mock_packed_arm_planning(
            monkeypatch,
            generator,
            "embodichain.lab.sim.atomic_skills.primitives.coordinated_placement",
            independent_plan,
            packed=packed is True,
        )
    action = _bind_action(
        generator,
        CoordinatedPlacement(
            default_options=CoordinatedPlacementOptions(
                release=release,
                hand_interp_steps=4,
                hold_steps=hold_steps,
                retreat_steps=5,
            ),
        ),
    )
    placing = _held(
        ObjectSemantics(
            affordance=AntipodalAffordance(),
            geometry={},
            entity_id="placing",
            label="placing",
        )
    )
    support = _held(
        ObjectSemantics(
            affordance=AntipodalAffordance(),
            geometry={},
            entity_id="support",
            label="support",
        )
    )
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={
            "left_arm": placing,
            "right_arm": support,
        },
    )
    invocation = SkillInvocation(
        skill_id="coordinated_placement",
        goal=CoordinatedPlacementGoal(
            placing_object_target_pose=torch.eye(4),
            support_object_target_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "placing", "support"),
        motion_policy=MotionPolicy(
            sample_count=30, strategy="motion_gen" if packed else "ik_interp"
        ),
    )
    context = _dual_context(task)

    plan = _plan_action(action, invocation, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    assert plan.plan_success.tolist() == [True, True]
    assert plan.commands.frame_count == 30
    assert {target.target_id for target in plan.commands.targets} == {
        "left_arm",
        "left_hand",
        "right_arm",
        "right_hand",
    }
    projected_placing = projected.get_held_object("left_arm")
    if release:
        assert projected_placing is None
    else:
        assert projected_placing is not None
        assert projected_placing.semantics is placing.semantics
        assert torch.equal(projected_placing.object_to_eef, placing.object_to_eef)
    projected_support = projected.get_held_object("right_arm")
    assert projected_support is not None
    assert projected_support.semantics is support.semantics
    assert tuple(segment.name for segment in plan.segments) == expected_segments
    assert plan.segments[0].start == 0
    assert all(
        previous.stop == current.start
        for previous, current in zip(plan.segments, plan.segments[1:])
    )
    assert plan.segments[-1].stop == plan.commands.frame_count
    if packed:
        grouped.assert_called_once()
        requests = grouped.call_args.args[1]
        assert requests["left_arm"][1].shape == (NUM_ENVS, 2, 4, 4)
        assert requests["right_arm"][1].shape == (NUM_ENVS, 1, 4, 4)
        if packed is True:
            assert plan.diagnostics.metadata["packed_motion_groups"][0]["stages"] == [
                "approach"
            ]
        else:
            assert "packed_motion_groups" not in plan.diagnostics.metadata


def test_coordinated_placement_rejects_one_object_held_by_both_arms() -> None:
    generator = _dual_motion_generator()
    action = _bind_action(generator, CoordinatedPlacement())
    semantics = _semantics()
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={
            "left_arm": _held(semantics),
            "right_arm": _held(semantics),
        },
    )
    invocation = SkillInvocation(
        skill_id="coordinated_placement",
        goal=CoordinatedPlacementGoal(
            placing_object_target_pose=torch.eye(4),
            support_object_target_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "placing", "support"),
        motion_policy=MotionPolicy(sample_count=30),
    )

    plan = _plan_action(action, invocation, _dual_context(task))

    assert plan.plan_success.tolist() == [False, False]
    assert _joint_trajectory(plan).waypoint_count == 0
    generator.robot.compute_ik.assert_not_called()


@pytest.mark.parametrize("packed", [False, True])
def test_failed_grouped_placing_arm_blocks_commands_and_retains_batch_evidence(
    monkeypatch: pytest.MonkeyPatch,
    packed: bool,
) -> None:
    generator = _dual_motion_generator()
    generator.planner.supports_multi_part = packed
    action = _bind_action(generator, CoordinatedPlacement())
    placing = _semantics()
    support = ObjectSemantics(
        affordance=AntipodalAffordance(), geometry={}, entity_id="other", label="other"
    )
    context = _dual_context(
        TaskState(
            batch_size=NUM_ENVS,
            device="cpu",
            held_objects={"left_arm": _held(placing), "right_arm": _held(support)},
        )
    )
    trace = {
        "control_parts": ["left_arm", "right_arm"],
        "scene_batch_size": NUM_ENVS,
        "control_part_count": 2,
        "actor_batch_size": 2 * NUM_ENVS,
        "policy_forward_calls": 3,
    }
    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.coordinated_placement."
        "plan_named_arm_trajectories",
        lambda *args: (
            {
                "left_arm": (
                    torch.zeros(NUM_ENVS, dtype=torch.bool),
                    torch.zeros(NUM_ENVS, 3, ARM_DOF),
                ),
                "right_arm": (
                    torch.ones(NUM_ENVS, dtype=torch.bool),
                    torch.ones(NUM_ENVS, 3, ARM_DOF),
                ),
            },
            trace if packed else None,
        ),
    )
    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.coordinated_placement."
        "plan_named_arm_trajectory",
        lambda *args: pytest.fail(
            "dependent retreat planned after complete approach failure"
        ),
    )
    invocation = SkillInvocation(
        skill_id="coordinated_placement",
        goal=CoordinatedPlacementGoal(torch.eye(4), torch.eye(4)),
        binding=_dual_binding(action, "placing", "support"),
        motion_policy=MotionPolicy(strategy="motion_gen", sample_count=40),
    )

    plan = _plan_action(action, invocation, context)

    assert plan.plan_success.tolist() == [False, False]
    assert plan.commands.frame_count == 0
    if packed:
        assert plan.diagnostics.metadata["packed_motion_groups"] == [
            {"stages": ["approach"], **trace}
        ]
    else:
        assert "packed_motion_groups" not in plan.diagnostics.metadata


def test_coordinated_placement_holds_only_environment_with_ik_failure() -> None:
    generator = _dual_motion_generator()
    original_compute_ik = generator.robot.compute_ik.side_effect

    def fail_second_support_arm(
        pose: torch.Tensor,
        name: str,
        joint_seed: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        success, qpos = original_compute_ik(
            pose=pose,
            name=name,
            joint_seed=joint_seed,
            **kwargs,
        )
        if name == "right_arm":
            success = success.clone()
            success[1] = False
        return success, qpos

    generator.robot.compute_ik.side_effect = fail_second_support_arm
    action = _bind_action(
        generator,
        CoordinatedPlacement(
            default_options=CoordinatedPlacementOptions(
                hand_interp_steps=4,
                hold_steps=3,
                retreat_steps=5,
            )
        ),
    )
    placing = _held(
        ObjectSemantics(
            affordance=AntipodalAffordance(),
            geometry={},
            entity_id="placing",
            label="placing",
        )
    )
    support = _held(
        ObjectSemantics(
            affordance=AntipodalAffordance(),
            geometry={},
            entity_id="support",
            label="support",
        )
    )
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"left_arm": placing, "right_arm": support},
    )
    context = _dual_context(task)
    invocation = SkillInvocation(
        skill_id="coordinated_placement",
        goal=CoordinatedPlacementGoal(
            placing_object_target_pose=torch.eye(4),
            support_object_target_pose=torch.eye(4),
        ),
        binding=_dual_binding(action, "placing", "support"),
        motion_policy=MotionPolicy(sample_count=30),
    )

    plan = _plan_action(action, invocation, context)
    projected = plan.expected_effects.apply(context.task, plan.plan_success)

    assert plan.plan_success.tolist() == [True, False]
    trajectory = _joint_trajectory(plan)
    assert not torch.allclose(trajectory.positions[0], context.robot.qpos[0])
    assert torch.allclose(
        trajectory.positions[1],
        context.robot.qpos[1].unsqueeze(0).expand(30, -1),
    )
    assert all(not frame.active_mask[1].item() for frame in plan.commands.frames)
    supported = projected.get_held_object("right_arm")
    assert supported is not None
    assert supported.env_mask.tolist() == [True, True]
    still_placing = projected.get_held_object("left_arm")
    assert still_placing is not None
    assert still_placing.env_mask.tolist() == [False, True]


def test_coordinated_pickment_rejects_curobo_motion_generation() -> None:
    generator = _dual_motion_generator()
    generator.planner.cfg.planner_type = "curobo"
    policy = MotionPolicy(strategy="motion_gen", sample_count=30)
    pick = _bind_action(
        generator,
        CoordinatedPickment(),
    )
    pick_invocation = SkillInvocation(
        skill_id="coordinated_pickment",
        goal=CoordinatedPickGoal(
            semantics=ObjectSemantics(
                affordance=AntipodalAffordance(),
                geometry={},
                entity_id="object",
                label="object",
            ),
            object_target_pose=torch.eye(4),
            object_initial_pose=torch.eye(4),
        ),
        binding=_dual_binding(pick, "left", "right"),
        motion_policy=policy,
    )

    with pytest.raises(ValueError, match="not supported"):
        _plan_action(pick, pick_invocation, _dual_context())


@pytest.mark.parametrize("case_id", ["place", "move_held_object", "press"])
def test_composed_actions_materialize_velocity_and_end_in_zero_hold(
    case_id: str,
) -> None:
    plan = _plan_segment_contract_case(case_id)
    trajectory = _joint_trajectory(plan)
    assert trajectory.velocities is not None
    assert torch.isfinite(trajectory.velocities).all()
    for endpoint in plan.commands.frames[-1].commands:
        assert torch.equal(
            endpoint.payload.velocities, torch.zeros_like(endpoint.payload.positions)
        )
    # Constant joint intervals must not acquire spurious velocity from a neighbor.
    stationary = trajectory.positions[:, 1:] == trajectory.positions[:, :-1]
    assert torch.count_nonzero(trajectory.velocities[:, :-1][stationary]) == 0
    assert torch.count_nonzero(trajectory.velocities[:, 1:][stationary]) == 0
    assert torch.count_nonzero(trajectory.velocities[:, 0]) == 0


def test_position_only_motion_policy_emits_explicit_zero_velocity() -> None:
    action = _bind_action(_motion_generator(), MoveJoints())
    invocation = replace(
        _invocation(action, JointPositionGoal(torch.ones(ARM_DOF)), sample_count=5),
        motion_policy=MotionPolicy(sample_count=5, velocity_targets="zero"),
    )
    plan = _plan_action(action, invocation, _context())
    for frame in plan.commands.frames:
        for endpoint in frame.commands:
            assert torch.count_nonzero(endpoint.payload.velocities) == 0


def test_move_joints_supports_sparse_trapezoidal_planning() -> None:
    """MoveJoints passes a sparse goal through the native time-profile backend."""
    generator = _motion_generator()
    planner = object.__new__(TrapezoidalPlanner)
    planner.cfg = SimpleNamespace(planner_type="trapezoidal")
    planner.device = torch.device("cpu")
    planner.robot = generator.robot
    generator.planner = planner
    action = _bind_action(generator, MoveJoints())
    target = torch.full((NUM_ENVS, ARM_DOF), 0.1)
    invocation = replace(
        _invocation(action, JointPositionGoal(target), sample_count=5),
        motion_policy=MotionPolicy(
            strategy="motion_gen",
            sample_count=5,
            plan_opts=TrapezoidalPlanOptions(
                sample_interval=2,
                backend="torch",
            ),
        ),
    )

    plan = _plan_action(action, invocation, _context())

    trajectory = _joint_trajectory(plan)
    torch.testing.assert_close(trajectory.positions[:, -1, :ARM_DOF], target)
    assert trajectory.velocities is not None
    assert torch.count_nonzero(trajectory.velocities[:, 1:-1, :ARM_DOF]) > 0
    assert torch.count_nonzero(trajectory.velocities[:, -1]) == 0


def test_move_joints_holds_stationary_trapezoidal_goal() -> None:
    """MoveJoints emits a zero-derivative hold for a stationary goal."""
    generator = _motion_generator()
    planner = object.__new__(TrapezoidalPlanner)
    planner.cfg = SimpleNamespace(planner_type="trapezoidal")
    planner.device = torch.device("cpu")
    planner.robot = generator.robot
    generator.planner = planner
    action = _bind_action(generator, MoveJoints())
    target = torch.zeros(NUM_ENVS, ARM_DOF)
    invocation = replace(
        _invocation(action, JointPositionGoal(target), sample_count=5),
        motion_policy=MotionPolicy(
            strategy="motion_gen",
            sample_count=5,
            plan_opts=TrapezoidalPlanOptions(
                sample_interval=2,
                backend="torch",
            ),
        ),
    )

    trajectory = _joint_trajectory(_plan_action(action, invocation, _context()))

    arm_positions = trajectory.positions[:, :, :ARM_DOF]
    torch.testing.assert_close(
        arm_positions, target[:, None, :].expand_as(arm_positions)
    )
    assert trajectory.velocities is not None
    torch.testing.assert_close(
        trajectory.velocities[:, :, :ARM_DOF],
        torch.zeros_like(trajectory.velocities[:, :, :ARM_DOF]),
    )


def test_move_held_object_retimes_arm_derivatives() -> None:
    generator = _motion_generator()
    q = torch.tensor([0.0, 0.1, 0.3]).view(1, 3, 1).expand(NUM_ENVS, -1, ARM_DOF)
    generator.generate = Mock(
        return_value=PlanResult(
            success=True,
            positions=q,
            velocities=torch.full_like(q, 0.7),
            dt=torch.tensor([[0.0, 0.1, 0.2]]).expand(NUM_ENVS, -1),
        )
    )
    # Public results normalize success before a primitive consumes them.
    generator.generate.return_value.success = torch.ones(NUM_ENVS, dtype=torch.bool)
    action = _bind_action(generator, MoveHeldObject())
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held()})
    plan = _plan_action(
        action,
        _invocation(action, HeldObjectPoseGoal(torch.eye(4)), sample_count=3),
        _context(task),
    )
    trajectory = _joint_trajectory(plan)
    assert trajectory.velocities is not None
    # Both source segments move at 1 rad/s: 0.1/0.1 and 0.2/0.2.
    torch.testing.assert_close(
        trajectory.velocities[:, 1:-1, :ARM_DOF],
        torch.ones_like(trajectory.velocities[:, 1:-1, :ARM_DOF]),
    )
    assert torch.count_nonzero(trajectory.velocities[:, 0]) == 0
    assert torch.count_nonzero(trajectory.velocities[:, -1]) == 0
    assert torch.count_nonzero(trajectory.velocities[:, :, ARM_DOF:]) == 0


def _expanded_antipodal_candidates() -> torch.Tensor:
    candidates = torch.eye(4).repeat(2, 1, 1)
    candidates[:, 0, 3] = torch.tensor([0.0, 0.02])
    return candidates


def _expanded_context(
    task: TaskState | None = None,
    *,
    scene: SceneSnapshot | None = None,
) -> PlanningContext:
    return replace(
        _context(task, scene=scene),
        affordance_sampling=AffordanceSamplingContext(count=2, seed=7),
    )


@pytest.mark.parametrize("mesh_scope", ("object", "link"))
def test_pickup_samples_distinct_feasible_grasps_through_affordance(
    mesh_scope: str,
) -> None:
    generator = _motion_generator()
    generator.robot.compute_batch_ik.side_effect = lambda *, pose, name, joint_seed: (
        torch.ones(pose.shape[:2], dtype=torch.bool),
        joint_seed.clone(),
    )
    action = _bind_action(generator, PickUp())
    object_poses = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    candidates = _expanded_antipodal_candidates()
    candidates[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (candidates.clone(), torch.tensor([0.0, 0.1])) for _ in range(NUM_ENVS)
        ]
    )
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(
            mesh_vertices=torch.zeros(3, 3),
            mesh_triangles=torch.tensor([[0, 1, 2]]),
            mesh_scope=mesh_scope,
        ),
        geometry={},
        entity_id="cube",
    )

    plan = _plan_action(
        action,
        _invocation(
            action,
            GraspGoal(semantics=semantics, object_pose=object_poses),
            sample_count=20,
        ),
        _expanded_context(),
    )

    assert plan.plan_success.all()
    sample = plan.diagnostics.metadata["affordance_sample"]["grasp"]
    assert sample["candidate_ids"] == [0, 1]
    held = plan.expected_effects.apply(
        _expanded_context().task, plan.plan_success
    ).get_held_object("arm")
    assert held is not None
    torch.testing.assert_close(held.object_to_eef[:, 0, 3], torch.tensor([0.0, 0.02]))


def test_axis_align_samples_preferred_grasps_through_affordance() -> None:
    action = _bind_action(_motion_generator(), AxisAlign())
    candidate = torch.eye(4)
    candidate[:3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([math.radians(70), 0.0, 0.0])
    )
    candidates = candidate.repeat(2, 1, 1)
    # Candidate zero is aligned before the upright bias. Candidate one is
    # aligned after that rotation and costs more in the geometric sampler.
    candidates[1, :3, :3] = (
        axis_angle_to_rotation_matrix(torch.tensor([0.0, -math.pi / 4, 0.0]))
        @ candidate[:3, :3]
    )
    candidates[:, 0, 3] = torch.tensor([0.0, 0.02])
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (candidates.clone(), torch.tensor([0.0, 0.1])) for _ in range(NUM_ENVS)
        ]
    )
    semantics = ObjectSemantics(
        affordance=AxisAlignAffordance(
            mesh_vertices=torch.zeros(3, 3),
            mesh_triangles=torch.tensor([[0, 1, 2]]),
            internal_axis=torch.tensor([1.0, 0.0, 0.0]),
        ),
        geometry={},
        entity_id="target",
    )

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="axis_align",
            goal=AxisAlignGoal(semantics=semantics),
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=20),
            skill_options=AxisAlignOptions(
                target_axis=torch.tensor([0.0, 0.0, 1.0]),
                approach_direction=candidate[:3, 2],
            ),
        ),
        _expanded_context(
            scene=_target_scene(
                torch.eye(4).repeat(NUM_ENVS, 1, 1),
                timestamp=0.0,
                version=0,
            )
        ),
    )

    assert plan.plan_success.all()
    assert plan.diagnostics.metadata["affordance_sample"]["grasp"]["candidate_ids"] == [
        0,
        1,
    ]


@pytest.mark.parametrize("action_type", (Slide, OpenDoor))
def test_articulated_actions_sample_handle_grasps_through_affordance(
    action_type: type[AtomicSkill],
) -> None:
    action = _bind_action(_motion_generator(), action_type())
    candidates = _expanded_antipodal_candidates()
    candidates[0, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([math.radians(70), 0.0, 0.0])
    )
    candidates[1, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([math.pi / 2, 0.0, 0.0])
    )
    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(
        return_value=[
            (candidates.clone(), torch.tensor([0.0, 0.1])) for _ in range(NUM_ENVS)
        ]
    )
    if action_type is Slide:
        affordance = SlideAffordance(
            mesh_vertices=torch.zeros(3, 3),
            mesh_triangles=torch.tensor([[0, 1, 2]]),
            translation_axis=torch.tensor([0.0, -1.0, 0.0]),
        )
        goal = SlideGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="handle"),
            torch.eye(4),
        )
        options = SlideOptions(hand_interp_steps=3)
        scene = None
        sample_count = 18
    else:
        affordance = _door_affordance()
        goal = OpenDoorGoal(
            ObjectSemantics(
                affordance=affordance,
                geometry={},
                entity_id=DOOR_ENTITY_ID,
            ),
            torch.eye(4),
            open_fraction=0.5,
        )
        options = OpenDoorOptions(hand_interp_steps=3, door_waypoint_count=4)
        scene = _door_scene()
        sample_count = 18

    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=goal,
            binding=_binding(action),
            motion_policy=MotionPolicy(sample_count=sample_count),
            skill_options=options,
        ),
        _expanded_context(scene=scene),
    )

    assert plan.plan_success.all()
    assert plan.diagnostics.metadata["affordance_sample"]["grasp"]["candidate_ids"] == [
        0,
        1,
    ]


def test_press_and_twist_report_affordance_pose_samples() -> None:
    cases = (
        (
            Press(),
            PressGoal(
                ObjectSemantics(
                    affordance=PressAffordance(press_position=(0.0, 0.0, 0.0)),
                    geometry={},
                    entity_id="button",
                ),
                torch.eye(4),
            ),
            PressOptions(hand_interp_steps=3),
            24,
        ),
        (
            Twist(),
            TwistGoal(
                ObjectSemantics(
                    affordance=TwistAffordance(
                        grasp_position=(0.1, 0.0, 0.0),
                        axis_origin=(0.0, 0.0, 0.0),
                        grasp_roll_range=(-0.2, 0.2),
                    ),
                    geometry={},
                    entity_id="knob",
                ),
                torch.eye(4),
            ),
            TwistOptions(hand_interp_steps=3),
            30,
        ),
    )

    for action, goal, options, sample_count in cases:
        action = _bind_action(_motion_generator(), action)
        plan = _plan_action(
            action,
            SkillInvocation(
                skill_id=action.skill_id,
                goal=goal,
                binding=_binding(action),
                motion_policy=MotionPolicy(sample_count=sample_count),
                skill_options=options,
            ),
            _expanded_context(),
        )

        assert plan.plan_success.all()
        sample = plan.diagnostics.metadata["affordance_sample"]
        assert sample["roll"][0] == pytest.approx(0.0)
        assert sample["roll"][1] != pytest.approx(0.0)


def test_assemble_place_reports_sampled_symmetry() -> None:
    action = _bind_action(_motion_generator(), Place())
    rotations = torch.eye(4).repeat(1, 1, 1)
    rotations[:, :3, :3] = axis_angle_to_rotation_matrix(
        torch.tensor([[0.0, 0.0, math.pi]])
    )
    affordance = AssembleAffordance(
        assemble_to_base_pose=torch.eye(4),
        symmetry_transforms=rotations,
    )
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects={"arm": _held(_semantics(entity_id="assemble_object"))},
    )

    plan = _plan_action(
        action,
        _invocation(
            action,
            AssembleGoal(
                affordance=affordance,
                base_pose=SceneEntityPose("base"),
            ),
        ),
        _expanded_context(
            task,
            scene=SceneSnapshot(
                timestamp=0.0,
                version=0,
                entities={"base": EntityState(torch.eye(4).repeat(NUM_ENVS, 1, 1))},
            ),
        ),
    )

    assert plan.plan_success.all()
    assert plan.diagnostics.metadata["affordance_sample"]["assembly"][
        "candidate_ids"
    ] == [0, 1]


def _record_motion_generation(
    generator: MotionGenerator,
) -> list[tuple[list[PlanState], object]]:
    """Replace backend generation with a successful two-sample recorder."""
    calls: list[tuple[list[PlanState], object]] = []

    def generate(target_states, options=None) -> PlanResult:
        calls.append((list(target_states), options))
        return PlanResult(
            success=torch.ones(NUM_ENVS, dtype=torch.bool),
            positions=torch.zeros(NUM_ENVS, 2, ARM_DOF),
            dt=torch.full((NUM_ENVS, 2), CONTROL_DT),
        )

    generator.generate = Mock(side_effect=generate)
    return calls


def test_open_door_motion_gen_rejects_uncertified_contact_path() -> None:
    """Reject endpoint-only planning for a constrained door path."""
    semantics = ObjectSemantics(
        affordance=_door_affordance(),
        geometry={},
        entity_id=DOOR_ENTITY_ID,
        label="door_handle",
    )
    generator = _motion_generator()
    calls = _record_motion_generation(generator)
    action = _bind_action(generator, OpenDoor())

    def sample_grasp(*, obj_poses: torch.Tensor, **_: object):
        grasp_pose = obj_poses.clone()
        grasp_pose[:, 0, 3] = 1.0
        return [
            (grasp_pose[index : index + 1], torch.zeros(1)) for index in range(NUM_ENVS)
        ]

    _GRASP_GENERATORS[id(action)].get_valid_grasp_poses = Mock(side_effect=sample_grasp)
    options = OpenDoorOptions(
        hand_interp_steps=3,
        door_waypoint_count=4,
        approach_distance=0.1,
        retract_distance=0.1,
    )

    invocation = SkillInvocation(
        skill_id="open_door",
        goal=OpenDoorGoal(
            semantics,
            SceneEntityPose("target"),
            open_fraction=1.0 / 3.0,
        ),
        binding=_binding(action),
        motion_policy=MotionPolicy(strategy="motion_gen", sample_count=24),
        skill_options=options,
    )
    with pytest.raises(ValueError, match="requires strategy='ik_interp'"):
        _plan_action(
            action,
            invocation,
            _context(scene=_door_scene(torch.eye(4).repeat(NUM_ENVS, 1, 1))),
        )
    assert calls == []


def test_push_object_motion_gen_rejects_uncertified_contact_path() -> None:
    """Reject endpoint-only planning for a constrained push path."""
    generator = _motion_generator()
    calls = _record_motion_generation(generator)
    action = _bind_action(generator, PushObject())
    object_pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    object_pose[:, 0, 3] = torch.tensor([0.4, 0.5])
    target_pose = object_pose.clone()
    target_pose[:, 1, 3] += torch.tensor([0.12, -0.12])
    scene = SceneSnapshot(
        timestamp=0.0,
        version=0,
        entities={
            "utensil": EntityState(object_pose),
            "slot": EntityState(target_pose),
        },
    )

    invocation = SkillInvocation(
        skill_id="push_object",
        goal=PushObjectGoal(
            _semantics(entity_id="utensil"),
            SceneEntityPose("slot"),
        ),
        binding=_binding(action),
        motion_policy=MotionPolicy(strategy="motion_gen", sample_count=24),
        skill_options=PushObjectOptions(
            hand_interp_steps=3,
            approach_height=0.1,
            retract_height=0.08,
            contact_distance=0.03,
        ),
    )
    with pytest.raises(ValueError, match="requires strategy='ik_interp'"):
        _plan_action(action, invocation, _context(scene=scene))
    assert calls == []


@pytest.mark.parametrize(
    "twist", [float("nan"), torch.tensor([0.0, float("inf")]), torch.zeros(2, 1)]
)
def test_axis_align_rejects_invalid_frozen_twists(twist) -> None:
    with pytest.raises(ValueError, match="alignment_twist_rad"):
        AxisAlignOptions(alignment_twist_rad=twist)


@pytest.mark.parametrize(
    "offset",
    [torch.zeros(2), torch.zeros(2, 2), torch.tensor([float("nan"), 0.0, 0.0])],
)
def test_axis_align_rejects_invalid_alignment_offsets(offset: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="alignment_offset_m"):
        AxisAlignOptions(alignment_offset_m=offset)


@pytest.mark.parametrize("direction", [torch.zeros(2, 3), torch.ones(2, 2)])
def test_pickup_rejects_invalid_per_row_approach(direction: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="approach_direction"):
        PickUpOptions(approach_direction=direction)


def test_failed_pick_approach_does_not_plan_a_cartesian_lift() -> None:
    generator = _motion_generator()
    original = generator.generate

    def fail(states, options=None):
        result = original(states, options=options)
        result.success[:] = False
        return result

    generator.generate = Mock(side_effect=fail)
    action = _bind_action(generator, PickUp())
    pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="pick_up",
            goal=GraspGoal(semantics=_semantics(entity_id="target"), grasp_xpos=pose),
            binding=_binding(action),
            motion_policy=MotionPolicy(strategy="ik_interp", sample_count=20),
            skill_options=PickUpOptions(cartesian_lift=True),
        ),
        _context(scene=_target_scene(pose, timestamp=0.0, version=0)),
    )
    assert not plan.plan_success.any()
    generator.generate.assert_called_once()


@pytest.mark.parametrize("screen", [False, True])
def test_pick_downstream_screen_retries_from_neighbouring_seeds(screen: bool) -> None:
    """A pose missed from the previous pose is tried from the lift and the next pose."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    approach, target = torch.eye(4), torch.eye(4)
    approach[2, 3] = 0.1
    shape = (NUM_ENVS, 1, 2)
    solved = torch.ones(shape, dtype=torch.bool)
    lift_qpos = torch.full((*shape, ARM_DOF), 0.3)
    target_qpos = torch.full((*shape, ARM_DOF), 0.7)
    zeros = torch.zeros(*shape, ARM_DOF)
    results = [
        (solved, zeros),  # pre-grasp
        (solved, zeros),  # grasp
        (solved, lift_qpos),  # lift
        (~solved, zeros),  # approach pose from the lift pose
        (~solved, zeros),  # target from the unsolved approach pose
        *(
            [
                (solved, target_qpos),  # target from the lift pose
                (solved, zeros),  # approach pose from the target
            ]
            if screen
            else []
        ),
    ]
    action._compute_batch_candidate_ik = Mock(side_effect=results)

    _, ik_success, _ = action._select_feasible_grasp_variants(
        torch.eye(4).repeat(NUM_ENVS, 1, 1, 1),
        torch.zeros(NUM_ENVS, ARM_DOF),
        torch.eye(4).repeat(NUM_ENVS, 1, 1),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(
            downstream_object_target_poses=(approach, target),
            screen_downstream_approach=screen,
        ),
        torch.tensor((0.0, 0.0, 1.0)),
    )

    calls = action._compute_batch_candidate_ik.call_args_list
    assert len(calls) == len(results)
    assert bool(ik_success.all()) is screen
    if screen:
        torch.testing.assert_close(calls[5].args[1], lift_qpos)
        torch.testing.assert_close(calls[6].args[1], target_qpos)


def test_place_approach_clearance_matches_the_approach_height() -> None:
    """A pickup screens the raised pose that Place actually approaches from."""
    assert PlaceOptions(lift_height=0.1).approach_clearance == pytest.approx(0.1)
    assert PlaceOptions(
        lift_height=0.1, approach_lift_height=0.25
    ).approach_clearance == pytest.approx(0.25)
    assert (
        PlaceOptions(lift_height=0.1, approach_lift_height=0.0).approach_clearance
        == 0.0
    )
    # A capped approach depends on the release pose itself.
    assert (
        PlaceOptions(
            lift_height=0.1, approach_lift_height=0.25, max_approach_retract_z=1.0
        ).approach_clearance
        == 0.0
    )


def test_place_descent_passes_through_evenly_spaced_poses() -> None:
    approach = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    approach[:, 2, 3] = 0.1
    release = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    release[:, :3, :3] = torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    poses = Place._descent_waypoints(
        approach, release, PlaceOptions(approach_waypoint_spacing=0.03)
    )
    # Four 2.5 cm steps from 10 cm down; every pose keeps the release rotation.
    assert [round(float(pose[0, 0, 2, 3]), 4) for pose in poses] == [
        0.075,
        0.05,
        0.025,
    ]
    assert all(torch.equal(pose[:, 0, :3, :3], release[:, :3, :3]) for pose in poses)
    assert Place._descent_waypoints(approach, release, PlaceOptions()) == []


def test_place_cartesian_approach_preserves_goal_and_closing_pressure() -> None:
    generator = _motion_generator()
    generator.generate = Mock(wraps=generator.generate)
    action = _bind_action(generator, Place())
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held()})
    goal = torch.eye(4)
    goal[0, 3] = 0.1
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="place",
            goal=PlaceGoal(goal),
            binding=_binding(action),
            motion_policy=MotionPolicy(strategy="ik_interp", sample_count=20),
            skill_options=PlaceOptions(cartesian_approach=True),
        ),
        _context(task),
    )
    states = generator.generate.call_args_list[-2].args[0]
    options = generator.generate.call_args_list[0].kwargs["options"]
    assert options.preserve_cartesian_samples
    torch.testing.assert_close(states[-1].xpos, goal.expand(NUM_ENVS, -1, -1))
    assert plan.plan_success.all()
    approach = plan.segment("approach")
    hand = _joint_command_positions(plan, "hand")
    torch.testing.assert_close(
        hand[:, approach.start : approach.stop],
        torch.ones_like(hand[:, approach.start : approach.stop]),
    )


def test_new_skill_options_preserve_existing_positional_arguments() -> None:
    handover = HandOverOptions(0.10, 0.25)
    assert handover.lift_height == 0.25
    assert handover.grasp_retract_distance == 0.0
    place = PlaceOptions(5, 0, 0.1, None, 1, True)
    assert place.preserve_current_object_orientation is True
    assert place.cartesian_approach is False
    assert HandOverOptions(grasp_retract_distance=0.02).grasp_retract_distance == 0.02
    assert PlaceOptions(cartesian_approach=True).cartesian_approach is True


@pytest.mark.parametrize("control_dt", [0.04, 0.02])
@pytest.mark.parametrize("partial_failure", [False, True])
@pytest.mark.parametrize("sample_count", [9, 20])
def test_place_required_waypoints_survive_real_cartesian_retiming(
    monkeypatch, control_dt: float, partial_failure: bool, sample_count: int
) -> None:
    """Exercise final commands with exact IK/FK and the real adaptive retimer."""
    monkeypatch.setattr(
        MotionGenerator, "_interpolate_cartesian_with_limits", _REAL_CARTESIAN_RETIMING
    )
    generator = _motion_generator()
    del generator._solve_cartesian_waypoints  # Use real row-scoped dispatch.

    def ik(pose, **kwargs):
        joints = pose.new_zeros((*pose.shape[:-2], ARM_DOF))
        joints[..., :3] = pose[..., :3, 3]
        valid = torch.ones(pose.shape[:-2], dtype=torch.bool)
        if partial_failure:
            for row, env_id in enumerate(kwargs.get("env_ids", range(pose.shape[0]))):
                if env_id == 1:
                    valid[row] &= ~(
                        torch.isclose(joints[row, ..., 0], torch.tensor(0.1))
                        & (joints[row, ..., 1] > 0)
                    )
        return valid, joints

    def fk(qpos, **kwargs):
        poses = torch.eye(4).expand(*qpos.shape[:-1], 4, 4).clone()
        poses[..., :3, 3] = qpos[..., :3]
        return poses

    generator.robot.compute_ik.side_effect = ik
    generator.robot.compute_batch_ik.side_effect = ik
    generator.robot.compute_fk.side_effect = fk
    action = _bind_action(generator, Place())
    points = torch.tensor([[0.1, 0, 0], [0.1, 0.02, 0], [0.2, 0.02, 0]])
    goals = torch.eye(4).repeat(NUM_ENVS, len(points), 1, 1)
    goals[..., :3, 3] = points
    if partial_failure:
        goals[1, -1, 0, 3] = 1000.0
    task = TaskState(batch_size=NUM_ENVS, device="cpu", held_objects={"arm": _held()})
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="place",
            goal=PlaceGoal(goals),
            binding=_binding(action),
            motion_policy=MotionPolicy(
                strategy="ik_interp",
                sample_count=sample_count,
                velocity_limit=0.2,
                acceleration_limit=0.5,
            ),
            skill_options=PlaceOptions(cartesian_approach=True, lift_height=0.0),
        ),
        replace(_context(task), control_dt=control_dt),
    )
    assert plan.plan_success.tolist() == [True, not partial_failure]
    commands = _joint_command_positions(plan, "arm")[plan.plan_success]
    for row in commands:
        cursor = 0
        for point in points:
            matches = torch.isclose(row[cursor:, :3], point, rtol=0, atol=1e-6).all(
                dim=-1
            )
            assert matches.any()
            cursor += int(matches.nonzero()[0])
    velocity = commands.diff(dim=1) / control_dt
    acceleration = (
        torch.cat([velocity[:, :1], velocity.diff(dim=1), -velocity[:, -1:]], dim=1)
        / control_dt
    )
    assert velocity.abs().max() <= 0.2 + 1e-6
    assert acceleration.abs().max() <= 0.5 + 1e-5


def test_inactive_named_arm_rows_never_enter_ik_or_timing(monkeypatch):
    from embodichain.lab.sim.atomic_skills.primitives._helpers import (
        plan_named_arm_trajectory,
    )

    monkeypatch.setattr(
        MotionGenerator, "_interpolate_cartesian_with_limits", _REAL_CARTESIAN_RETIMING
    )
    generator = _motion_generator()
    del generator._solve_cartesian_waypoints

    def ik(pose, *, env_ids, **kwargs):
        # A redundant solver could choose a different posture even for an FK hold.
        # Reject any attempt to send the inactive physical row through IK.
        assert tuple(env_ids) == (0,)
        joints = pose.new_zeros((*pose.shape[:-2], ARM_DOF))
        joints[..., :3] = pose[..., :3, 3]
        return torch.ones(pose.shape[:-2], dtype=torch.bool), joints

    def fk(qpos, **kwargs):
        poses = torch.eye(4).expand(*qpos.shape[:-1], 4, 4).clone()
        poses[..., :3, 3] = qpos[..., :3]
        return poses

    generator.robot.compute_ik.side_effect = ik
    generator.robot.compute_batch_ik.side_effect = ik
    generator.robot.compute_fk.side_effect = fk
    start = torch.zeros(NUM_ENVS, ARM_DOF)
    start[1, 3] = 1.254
    goals = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    goals[:, 0, 3] = 0.01
    success, commands = plan_named_arm_trajectory(
        generator,
        "arm",
        start,
        goals,
        2,
        MotionPolicy(strategy="ik_interp", sample_count=2, velocity_limit=0.005),
        0.02,
        active_mask=torch.tensor([True, False]),
        cartesian_linear=True,
    )
    assert success.tolist() == [True, False]
    torch.testing.assert_close(commands[1], start[1].expand_as(commands[1]))
    torch.testing.assert_close(commands[0, -1, :3], goals[0, :3, 3])


@pytest.mark.parametrize("scope", [None, (4, 1)])
@pytest.mark.parametrize("sample_count", [9, 20])
def test_pick_failed_approach_never_enters_lift_ik(monkeypatch, scope, sample_count):
    from embodichain.compute.trajectory import interpolate_minimum_jerk

    monkeypatch.setattr(
        MotionGenerator, "_interpolate_cartesian_with_limits", _REAL_CARTESIAN_RETIMING
    )
    monkeypatch.setattr(
        "embodichain.lab.sim.motion.motion_generator.interpolate_minimum_jerk",
        interpolate_minimum_jerk,
    )

    def run(failed):
        generator = _motion_generator()
        del generator._solve_cartesian_waypoints
        if scope is not None:
            generator._env_ids = scope
            generator.planner._planning_env_ids = scope
            generator.robot.get_qpos.side_effect = lambda name=None: torch.zeros(
                6, len(generator.robot.get_joint_ids(name=name))
            )
            generator.robot.get_qvel_limits.side_effect = (
                lambda name=None, joint_ids=None: torch.ones(
                    6,
                    len(
                        generator.robot.get_joint_ids(name=name)
                        if joint_ids is None
                        else joint_ids
                    ),
                )
            )
        rejected_id = 1

        def ik(pose, **kwargs):
            joints = pose.new_zeros((*pose.shape[:-2], ARM_DOF))
            joints[..., :3] = pose[..., :3, 3]
            valid = torch.ones(pose.shape[:-2], dtype=torch.bool)
            if failed:
                for row, env_id in enumerate(
                    kwargs.get("env_ids", range(pose.shape[0]))
                ):
                    if env_id == rejected_id:
                        hold = joints[row, ..., :3].abs().amax(dim=-1) < 1e-8
                        assert not hold.any(), "Rejected FK hold must never reenter IK"
                        valid[row] = False
            return valid, joints

        def fk(qpos, **kwargs):
            poses = torch.eye(4).expand(*qpos.shape[:-1], 4, 4).clone()
            poses[..., :3, 3] = qpos[..., :3]
            return poses

        generator.robot.compute_ik.side_effect = ik
        generator.robot.compute_batch_ik.side_effect = ik
        generator.robot.compute_fk.side_effect = fk
        action = _bind_action(generator, PickUp(), env_ids=scope)
        pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
        pose[:, 0, 3] = 0.1
        context = _context(scene=_target_scene(pose, timestamp=0.0, version=0))
        if scope is not None:
            context = replace(context, env_ids=torch.tensor(scope))
        plan = _plan_action(
            action,
            SkillInvocation(
                skill_id="pick_up",
                goal=GraspGoal(
                    semantics=_semantics(entity_id="target"), grasp_xpos=pose
                ),
                binding=_binding(action),
                motion_policy=MotionPolicy(
                    sample_count=sample_count,
                    strategy="ik_interp",
                    velocity_limit=0.2,
                    acceleration_limit=0.5,
                ),
                skill_options=PickUpOptions(cartesian_lift=True, lift_height=0.1),
            ),
            context,
        )
        assert plan.plan_success.tolist() == [True, not failed]
        commands = _joint_command_positions(plan, "arm")
        if failed:
            assert not commands[1].any()
        if scope is not None:
            assert generator._env_ids == generator.planner._planning_env_ids == scope
        return commands[0]

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@pytest.mark.parametrize("settle_steps", [0, 3])
def test_contact_pickup_preserves_other_arm_and_requires_physical_verification(
    settle_steps,
):
    from embodichain.lab.sim.atomic_skills import ContactGraspGoal

    generator = _dual_motion_generator()
    skill = _bind_action(generator, PickUp())
    context = _dual_context()
    context.robot.qpos[:, ARM_DOF:DUAL_ARM_DOF] = 0.37
    before = context.robot.qpos.clone()
    plan = _plan_action(
        skill,
        SkillInvocation(
            skill_id="pick_up",
            goal=ContactGraspGoal(torch.eye(4)),
            binding=_binding(skill, motion="left_arm", grasp="left_hand"),
            motion_policy=MotionPolicy(
                sample_count=12, interpolate_position_step=0.05 * CONTROL_DT
            ),
            skill_options=PickUpOptions(
                hand_interp_steps=4,
                grasp_settle_steps=settle_steps,
                lift_height=0.0185,
                pre_grasp_distance=0,
            ),
        ),
        context,
    )
    assert plan.plan_success.all()
    assert [segment.name for segment in plan.segments] == ["approach", "close", "lift"]
    torch.testing.assert_close(context.robot.qpos, before)
    positions = plan.joint_trajectory.positions
    close = next(segment for segment in plan.segments if segment.name == "close")
    assert close.stop - close.start == 4 + settle_steps
    closed = positions[:, close.stop - settle_steps - 1 : close.stop]
    torch.testing.assert_close(closed, closed[:, -1:].expand_as(closed))
    torch.testing.assert_close(
        positions[:, :, ARM_DOF:DUAL_ARM_DOF],
        before[:, None, ARM_DOF:DUAL_ARM_DOF].expand(-1, positions.shape[1], -1),
    )
    assert plan.expected_effects.is_empty
    assert plan.effect_verification.kind == "contact_grasp"
    assert plan.requires_effect_verification
    assert plan.scene_dependencies == ()
    projected = plan.expected_effects.apply(context.task, plan.plan_success)
    assert projected.get_held_object("left_arm") is None
    generator.robot.set_qpos.assert_not_called()


@pytest.mark.parametrize("pre_grasp_distance", [0.0, 0.03])
def test_contact_pickup_initial_lift_precedes_approach(
    pre_grasp_distance: float,
) -> None:
    from embodichain.lab.sim.atomic_skills import ContactGraspGoal

    generator = _dual_motion_generator()
    generator.generate = Mock(wraps=generator.generate)
    skill = _bind_action(generator, PickUp())
    plan = _plan_action(
        skill,
        SkillInvocation(
            skill_id="pick_up",
            goal=ContactGraspGoal(torch.eye(4)),
            binding=_binding(skill, motion="left_arm", grasp="left_hand"),
            motion_policy=MotionPolicy(
                sample_count=12, interpolate_position_step=0.05 * CONTROL_DT
            ),
            skill_options=PickUpOptions(
                hand_interp_steps=4,
                initial_lift_height=0.08,
                pre_grasp_distance=pre_grasp_distance,
                lift_height=0.0185,
            ),
        ),
        _dual_context(),
    )

    assert plan.plan_success.all()
    calls = generator.generate.call_args_list
    assert len(calls) == (4 if pre_grasp_distance else 3)
    initial_lift_target = calls[0].args[0][-1].xpos
    torch.testing.assert_close(
        initial_lift_target[:, :3, 3],
        torch.tensor([0.0, 0.0, 0.08]).expand(NUM_ENVS, -1),
    )
    torch.testing.assert_close(
        calls[-2].args[0][-1].xpos, torch.eye(4).repeat(NUM_ENVS, 1, 1)
    )
    assert plan.requires_effect_verification
    generator.robot.set_qpos.assert_not_called()


@pytest.mark.parametrize("occupied", ["held", "coordinated"])
def test_contact_pickup_rejects_occupied_task_resource(occupied):
    from embodichain.lab.sim.atomic_skills import (
        ContactGraspGoal,
        CoordinatedHeldObjectState,
    )

    generator = _dual_motion_generator()
    generator.generate = Mock(wraps=generator.generate)
    skill = _bind_action(generator, PickUp())
    pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    task = TaskState(
        batch_size=NUM_ENVS,
        device="cpu",
        held_objects=(
            {"left_arm": HeldObjectState(_semantics(), pose, pose)}
            if occupied == "held"
            else {}
        ),
        coordinated_held_objects=(
            {
                ("left_arm", "right_arm"): CoordinatedHeldObjectState(
                    _semantics(), pose, pose, pose, pose
                )
            }
            if occupied == "coordinated"
            else {}
        ),
    )
    with pytest.raises(ValueError, match="unoccupied"):
        _plan_action(
            skill,
            SkillInvocation(
                skill_id="pick_up",
                goal=ContactGraspGoal(torch.eye(4)),
                binding=_binding(skill, motion="left_arm", grasp="left_hand"),
            ),
            _dual_context(task),
        )
    generator.generate.assert_not_called()


@pytest.mark.parametrize(
    "bad_pose", [torch.zeros(3, 3), torch.full((4, 4), float("nan"))]
)
def test_contact_pickup_rejects_invalid_goal_pose(bad_pose):
    from embodichain.lab.sim.atomic_skills import ContactGraspGoal

    with pytest.raises(ValueError):
        ContactGraspGoal(bad_pose)


@pytest.mark.parametrize("step", [0.0, -0.01, float("nan"), float("inf"), None, True])
def test_motion_policy_rejects_invalid_cartesian_sampling_distance(step):
    with pytest.raises(ValueError, match="interpolate_position_step"):
        MotionPolicy(interpolate_position_step=step)


def test_contact_pickup_external_motion_uses_same_verification_contract():
    from embodichain.lab.sim.atomic_skills import (
        ContactGraspGoal,
        InstantiatedSkillMotion,
        RecoveryPolicy,
    )

    generator = _motion_generator()
    generator.robot.num_instances = 1
    get_qpos = generator.robot.get_qpos.side_effect
    generator.robot.get_qpos.side_effect = lambda name=None: get_qpos(name)[:1]
    generator.robot.get_qpos_limits.return_value = torch.tensor([-2.0, 2.0]).repeat(
        1, ARM_DOF, 1
    )
    generator.robot.get_qvel_limits.side_effect = None
    generator.robot.get_qvel_limits.return_value = torch.full((1, ARM_DOF), 10.0)
    generator.generate = Mock(wraps=generator.generate)
    skill = _bind_action(generator, PickUp())
    qpos = torch.zeros(1, ROBOT_DOF)
    context = PlanningContext(
        robot=RobotObservation(timestamp=0.0, qpos=qpos, qvel=qpos.clone()),
        task=TaskState.empty(1, "cpu"),
        scene=SceneSnapshot.empty(),
        env_ids=torch.tensor([0]),
        control_dt=CONTROL_DT,
    )
    hand_ids = list(generator.robot.get_joint_ids("hand"))

    class Source:
        def instantiate(self, request, current):
            positions = current.robot.qpos[:, None].repeat(1, 6, 1)
            positions[:, 3:, hand_ids] = 1
            return InstantiatedSkillMotion(
                trajectory=TimedTrajectory.from_uniform_step(
                    positions, env_ids=current.env_ids, step_dt=CONTROL_DT
                ),
                success=torch.ones(1, dtype=torch.bool),
                segment_lengths={"approach": 2, "close": 2, "lift": 2},
                initial_qpos=current.robot.qpos,
                source_id="contact_fixture",
                source_revision="1",
                unit_id="pickup",
                origin="test",
                grasp_pose=torch.eye(4).repeat(1, 1, 1),
                joint_names=tuple(generator.robot.joint_names),
            )

    invocation = SkillInvocation(
        skill_id="pick_up",
        goal=ContactGraspGoal(torch.eye(4)),
        binding=_binding(skill),
        skill_options=PickUpOptions(lift_height=0),
        recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
    )
    plan = _ACTION_ENGINES[id(skill)].plan(invocation, context, nominal_source=Source())
    assert plan.plan_success.all()
    assert plan.expected_effects.is_empty
    assert plan.effect_verification.kind == "contact_grasp"
    assert plan.requires_effect_verification
    generator.generate.assert_not_called()


def test_contact_pickup_keeps_failed_rows_at_observed_state():
    from embodichain.lab.sim.atomic_skills import ContactGraspGoal

    generator = _dual_motion_generator()
    original_ik = generator.robot.compute_ik.side_effect

    def fail_second_row(*args, **kwargs):
        valid, qpos = original_ik(*args, **kwargs)
        valid[1] = False
        return valid, qpos

    generator.robot.compute_ik.side_effect = fail_second_row
    skill = _bind_action(generator, PickUp())
    context = _dual_context()
    plan = _plan_action(
        skill,
        SkillInvocation(
            skill_id="pick_up",
            goal=ContactGraspGoal(torch.eye(4).repeat(NUM_ENVS, 1, 1)),
            binding=_binding(skill, motion="left_arm", grasp="left_hand"),
            skill_options=PickUpOptions(pre_grasp_distance=0),
        ),
        context,
    )
    assert plan.plan_success.tolist() == [True, False]
    torch.testing.assert_close(
        plan.joint_trajectory.positions[1],
        context.robot.qpos[1].expand(plan.joint_trajectory.waypoint_count, -1),
    )


def test_contact_pickup_monitors_late_bound_pose_until_acquisition():
    from embodichain.lab.sim.atomic_skills import ContactGraspGoal

    generator = _dual_motion_generator()
    skill = _bind_action(generator, PickUp())
    pose = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    context = _dual_context(scene=_target_scene(pose, timestamp=0.0, version=0))
    plan = _plan_action(
        skill,
        SkillInvocation(
            skill_id="pick_up",
            goal=ContactGraspGoal(SceneEntityPose("target")),
            binding=_binding(skill, motion="left_arm", grasp="left_hand"),
            skill_options=PickUpOptions(pre_grasp_distance=0),
        ),
        context,
    )
    assert plan.scene_dependencies == ("target",)
    assert (
        plan.scene_dependency_monitor_until["target"] == plan.segment("approach").stop
    )


def test_contact_pickup_propagates_nonprefix_environment_selection():
    from embodichain.lab.sim.atomic_skills import ContactGraspGoal

    generator = _dual_motion_generator()
    original_fk = generator.robot.compute_fk.side_effect

    def selected_fk(qpos, *, name, to_matrix, env_ids=None):
        assert tuple(env_ids) == (1,)
        return original_fk(qpos, name=name, to_matrix=to_matrix)

    generator.robot.compute_fk.side_effect = selected_fk
    skill = _bind_action(generator, PickUp(), env_ids=(1,))
    full_context = _dual_context()
    qpos = full_context.robot.qpos[[1]]
    context = PlanningContext(
        robot=RobotObservation(0.0, qpos, torch.zeros_like(qpos)),
        task=TaskState.empty(1, "cpu"),
        scene=SceneSnapshot.empty(),
        env_ids=torch.tensor([1]),
        control_dt=CONTROL_DT,
    )
    plan = _plan_action(
        skill,
        SkillInvocation(
            skill_id="pick_up",
            goal=ContactGraspGoal(torch.eye(4)),
            binding=_binding(skill, motion="left_arm", grasp="left_hand"),
            skill_options=PickUpOptions(pre_grasp_distance=0),
        ),
        context,
    )
    assert plan.plan_success.tolist() == [True]
    assert plan.joint_trajectory.env_ids.tolist() == [1]
    assert plan.joint_trajectory.positions.shape[0] == 1


def test_contact_pickup_rejects_rigid_options_before_scene_lookup():
    from embodichain.lab.sim.atomic_skills import ContactGraspGoal

    generator = _dual_motion_generator()
    generator.generate = Mock(wraps=generator.generate)
    skill = _bind_action(generator, PickUp())
    with pytest.raises(ValueError, match="without rigid-object options"):
        _plan_action(
            skill,
            SkillInvocation(
                skill_id="pick_up",
                goal=ContactGraspGoal(torch.eye(4)),
                binding=_binding(skill, motion="left_arm", grasp="left_hand"),
                skill_options=PickUpOptions(
                    downstream_object_target_poses=(SceneEntityPose("unavailable"),)
                ),
            ),
            _dual_context(),
        )
    generator.generate.assert_not_called()


def test_move_joints_preserves_authored_samples_and_cadence() -> None:
    generator = _motion_generator()
    action = _bind_action(generator, MoveJoints())
    samples = (
        torch.tensor([0.0, 0.001, 0.004, 0.005])
        .view(1, 4, 1)
        .expand(NUM_ENVS, -1, ARM_DOF)
        .clone()
    )
    invocation = _invocation(action, JointPositionGoal(samples), sample_count=90)
    invocation = replace(
        invocation, skill_options=MoveJointsOptions(preserve_samples=True)
    )
    plan = _plan_action(action, invocation, _context())
    torch.testing.assert_close(_joint_command_positions(plan, "arm"), samples)
    assert _joint_trajectory(plan).duration.tolist() == pytest.approx(
        [3 * CONTROL_DT] * NUM_ENVS
    )


@pytest.mark.parametrize(
    ("first_bad_sample", "velocity_limit", "displacement"),
    [
        (0, None, 1.0),  # Jump from the observed position, then hold.
        (1, 2.0, 1.0),  # A loose request cannot raise the Robot's 1 rad/s cap.
        (1, 0.3, 0.01),  # Within the Robot cap but above the requested speed.
    ],
)
def test_move_joints_rejects_overspeed_authored_samples_per_row(
    first_bad_sample: int, velocity_limit: float | None, displacement: float
) -> None:
    action = _bind_action(_motion_generator(), MoveJoints())
    context = _context()
    context.robot.qpos.fill_(0.5)
    samples = context.robot.qpos[:, None, :ARM_DOF].repeat(1, 2, 1)
    samples[0, 1, 0] += 0.002
    samples[1, first_bad_sample:, 0] += displacement
    invocation = replace(
        _invocation(action, JointPositionGoal(samples)),
        motion_policy=MotionPolicy(velocity_limit=velocity_limit),
        skill_options=MoveJointsOptions(preserve_samples=True),
    )
    plan = _plan_action(action, invocation, context)
    assert plan.plan_success.tolist() == [True, False]
    commands = _joint_command_positions(plan, "arm")
    torch.testing.assert_close(commands[0], samples[0])
    torch.testing.assert_close(
        commands[1], context.robot.qpos[1, :ARM_DOF].expand_as(commands[1])
    )


def test_move_end_effector_preserves_authored_cartesian_samples() -> None:
    generator = _motion_generator()
    calls = []
    generate = generator.generate

    def trace(*args, **kwargs):
        calls.append(kwargs["options"])
        return generate(*args, **kwargs)

    generator.generate = trace
    action = _bind_action(generator, MoveEndEffector())
    poses = torch.eye(4).repeat(NUM_ENVS, 5, 1, 1)
    invocation = replace(
        _invocation(action, EndEffectorPoseGoal(poses), sample_count=90),
        skill_options=MoveEndEffectorOptions(preserve_cartesian_samples=True),
    )
    _plan_action(action, invocation, _context())
    assert calls[0].preserve_cartesian_samples
    assert calls[0].sample_count == 6


def test_presampled_joint_commands_cannot_bypass_motion_gen_backend():
    action = _bind_action(_motion_generator(), MoveJoints())
    invocation = replace(
        _invocation(action, JointPositionGoal(torch.zeros(NUM_ENVS, 2, ARM_DOF))),
        motion_policy=MotionPolicy(strategy="motion_gen"),
        skill_options=MoveJointsOptions(preserve_samples=True),
    )
    with pytest.raises(ValueError, match="requires strategy"):
        _plan_action(action, invocation, _context())


@pytest.mark.parametrize("preserve", [False, True])
def test_timed_joint_trajectory_can_preserve_explicit_phase_boundary_velocities(
    preserve: bool,
):
    from embodichain.lab.sim.atomic_skills.policies import DynamicCollisionMode

    generator = _motion_generator()
    generator.robot.control_parts["whole_robot"] = object()
    action = _bind_action(generator, MoveJoints())
    context = _context()
    position = (
        torch.tensor([0.003, 0.006, 0.009])
        .view(1, 3, 1)
        .expand(NUM_ENVS, -1, ROBOT_DOF)
    )
    velocity = torch.full_like(position, 0.18)
    goal = JointPositionGoal(
        TimedTrajectory(
            positions=position,
            velocities=velocity,
            accelerations=None,
            dt=torch.full((NUM_ENVS, 3), CONTROL_DT),
            env_ids=context.env_ids,
        )
    )
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="move_joints",
            binding=_binding(action, motion="whole_robot"),
            goal=goal,
            motion_policy=MotionPolicy(dynamic_collision_mode=DynamicCollisionMode.OFF),
            skill_options=MoveJointsOptions(preserve_velocity_samples=preserve),
        ),
        context,
    )
    expected = velocity.clone()
    if not preserve:
        expected[:, 0] = expected[:, -1] = 0
    torch.testing.assert_close(_joint_trajectory(plan).velocities, expected)


def test_observed_move_joints_continues_with_live_state_and_explicit_velocity():
    """Check that one invocation consumes fresh observations without losing commands."""
    from embodichain.lab.sim.atomic_skills import RecoveryPolicy

    class Source:
        def __init__(self):
            self.observed_at = []

        def resolve(self, phase, start, stop, context, active_mask):
            assert phase == "adaptive"
            assert active_mask.all()
            if not context.is_preview:
                self.observed_at.append((start, stop, context.robot.timestamp))
            offsets = torch.arange(1, stop - start + 1, dtype=torch.float32) * 0.003
            positions = context.robot.qpos[:, None] + offsets[None, :, None]
            return TimedTrajectory(
                positions=positions,
                velocities=torch.full_like(positions, 0.18),
                accelerations=None,
                dt=torch.full(positions.shape[:2], CONTROL_DT),
                env_ids=context.env_ids,
            )

    generator = _motion_generator()
    generator.robot.control_parts["whole_robot"] = object()
    action = _bind_action(generator, MoveJoints())
    engine = _ACTION_ENGINES[id(action)]
    source = Source()
    engine.planning_services.register_joint_trajectory_source("fixture", source)
    invocation = SkillInvocation(
        skill_id="move_joints",
        invocation_id="adaptive_move",
        binding=_binding(action, motion="whole_robot"),
        goal=JointPositionGoal(ObservedJointTrajectory("fixture", "adaptive", (2, 1))),
        motion_policy=MotionPolicy(dynamic_collision_mode="off"),
        recovery_policy=RecoveryPolicy(max_replans=0, max_skill_retries=0),
        skill_options=MoveJointsOptions(preserve_velocity_samples=True),
    )
    context = _context()
    preview = engine.plan(invocation, replace(context, is_preview=True))
    assert preview.continuation is None
    assert _joint_trajectory(preview).waypoint_count == 3
    assert source.observed_at == []

    session = engine.start((invocation,), context)
    frames = []
    completed = 0
    for _ in range(10):
        tick = session.tick(context)
        completed += sum(event.kind.value == "skill_completed" for event in tick.events)
        if tick.command is not None:
            (command,) = tick.command.commands
            frames.append(command.payload)
            observed = command.payload.positions
            if len(frames) == 2:
                observed = observed + 0.01
            context = replace(
                context,
                robot=RobotObservation(
                    len(frames) * CONTROL_DT, observed, torch.zeros_like(observed)
                ),
            )
        if tick.status.value != "running":
            break

    assert session.status.value == "completed"
    assert completed == 1
    assert source.observed_at == [(0, 2, 0.0), (2, 3, 2 * CONTROL_DT)]
    assert [attempt.plan.invocation_id for attempt in session.plan_attempts] == [
        "adaptive_move",
        "adaptive_move",
    ]
    assert len(frames) == 3
    for payload, target in zip(frames, (0.003, 0.006, 0.019), strict=True):
        torch.testing.assert_close(
            payload.positions, torch.full_like(context.robot.qpos, target)
        )
        torch.testing.assert_close(
            payload.velocities, torch.full_like(context.robot.qvel, 0.18)
        )


@pytest.mark.parametrize(
    "within_pair,rerank,expected_label",
    [(False, False, 0), (True, False, 1), (False, True, 3), (True, True, 3)],
)
def test_pick_validated_pair_joint_travel_preserves_grasp_quality_order(
    within_pair: bool, rerank: bool, expected_label: int
) -> None:
    """Prefer the cheaper side of the best grasp without promoting a cheaper grasp."""
    generator = _motion_generator()
    action = _bind_action(generator, PickUp())
    objects = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    generator.robot.compute_fk.side_effect = None
    generator.robot.compute_fk.return_value = objects
    labels = torch.eye(4).repeat(4, 1, 1)
    labels[1::2, :3, :2] *= -1
    labels[2:, 0, 3] = 0.1

    def solve(poses, seed, manipulator):
        # Positive joint displacements from the zero posture are 3, 2, 1, 0
        # for the two sides of the two grasps. Both original TCPs start aligned.
        qpos = poses.new_zeros((*poses.shape[:-2], ARM_DOF))
        qpos[..., 0] = 2 * (poses[..., 0, 3] == 0) + (poses[..., 0, 0] > 0)
        return torch.ones_like(qpos[..., 0], dtype=torch.bool), qpos

    action._compute_batch_candidate_ik = solve
    selected = action._select_validated_grasp(
        labels,
        torch.arange(4).reshape(1, 2, 2).expand(NUM_ENVS, -1, -1),
        "paired",
        objects,
        torch.zeros(NUM_ENVS, ARM_DOF),
        JointPositionTarget("arm", tuple(range(ARM_DOF))),
        PickUpOptions(
            prefer_least_joint_motion_within_pair=within_pair,
            prefer_least_joint_motion=rerank,
        ),
        torch.tensor([0.0, 0.0, 1.0]),
        _context(),
        "pick",
    )
    assert selected.success.all()
    assert selected.metadata["candidate_ids"] == [expected_label] * NUM_ENVS
    torch.testing.assert_close(
        selected.poses, labels[expected_label].expand_as(objects)
    )


@pytest.mark.parametrize("already_held", [False, True])
@pytest.mark.parametrize("mask_failure", [False, True])
def test_handover_retries_certified_sides_after_interior_path_failure(
    monkeypatch: pytest.MonkeyPatch, already_held: bool, mask_failure: bool
) -> None:
    """Retain a good row and switch both hands, or just the receiver of an existing hold."""
    generator = _dual_motion_generator()
    action = _bind_action(generator, HandOver())
    semantics, _ = _handover_semantics()
    local = torch.eye(4).repeat(2, 1, 1)
    local[1, :3, :2] *= -1
    # Both roles request the sample label pair's +Z while switching wrist sides.
    action._downward_diagonal_approach_direction = Mock(
        return_value=(local[:, :3, 2], torch.ones(NUM_ENVS, dtype=torch.bool))
    )
    labels = Mock(
        return_value=(local, torch.tensor([0, 1]).expand(NUM_ENVS, 1, 2), "paired")
    )
    _GRASP_GENERATORS[id(action)].validated_labels = labels

    initial_approach = {}
    alternate_plans = []

    def plan_path(generator, name, start, targets, count, policy, dt):
        # Every endpoint passed the physical-label IK screen. Only the full
        # planner sees the collision on the way to the nearer roll in row 1.
        ok = torch.ones(NUM_ENVS, dtype=torch.bool)
        if not already_held or name == "right_arm":
            ok[1] = targets[1, -1, 0, 0] < 0
        if targets[1, -1, 0, 0] < 0:
            alternate_plans.append(name)
            count += 2
        first_call = name not in initial_approach
        marker = 0.1 if first_call else 0.2
        result = start[:, None].repeat(1, count, 1)
        result[..., 0] = marker
        if first_call:
            initial_approach[name] = marker
        return ok, result

    monkeypatch.setattr(
        "embodichain.lab.sim.atomic_skills.primitives.hand_over.plan_named_arm_trajectory",
        plan_path,
    )
    objects = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    objects[:, 0, 3] = torch.tensor([-0.8, 0.8])
    objects[:, 1, 3] = 0.2
    task = (
        TaskState(
            batch_size=NUM_ENVS,
            device="cpu",
            held_objects={"left_arm": _held(semantics)},
        )
        if already_held
        else None
    )
    context = _handover_context(objects, task)
    if mask_failure:
        context = replace(context, planning_mask=torch.tensor([True, False]))
    options = HandOverOptions(
        release_at_target=False,
        hand_interp_steps=2,
        pickup_prefer_least_joint_motion_within_pair=already_held,
    )
    count = 30
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="hand_over",
            goal=HandOverGoal(semantics, target_pose=torch.eye(4)),
            binding=_dual_binding(action, "source", "destination"),
            motion_policy=MotionPolicy(sample_count=count),
            skill_options=options,
        ),
        context,
    )
    assert plan.plan_success.tolist() == [True, not mask_failure]
    second_side = 0 if mask_failure else 1
    if mask_failure:
        assert not alternate_plans
        assert _joint_trajectory(plan).waypoint_count == count + options.hold_steps
    else:
        assert alternate_plans
    samples = plan.diagnostics.metadata["affordance_sample"]
    assert samples["receive_grasp"]["candidate_ids"] == [0, second_side]
    if already_held:
        assert samples.keys() == {"receive_grasp"}
        assert labels.call_count == 1
        receiver = "right_arm"
        approach = "transfer"
    else:
        # The arms swap roles between arenas; row 1 needs the fourth of the
        # four possible source/receiver combinations.
        assert samples["pickup_grasp"]["candidate_ids"] == [0, second_side]
        assert samples["receive_grasp"]["control_parts"] == ["right_arm", "left_arm"]
        assert labels.call_count == 4
        receiver = "left_arm"
        approach = "pickup_approach"
    held = plan.effect_candidates.held_object_updates[receiver]
    torch.testing.assert_close(
        held.object_to_eef[1, :3, :3], local[second_side, :3, :3]
    )
    assert _joint_trajectory(plan).positions[
        0, plan.segment(approach).stop - 1, 0
    ] == pytest.approx(initial_approach["left_arm"])


def test_hand_motion_steps_follow_the_hand_velocity_limit() -> None:
    from embodichain.lab.sim.atomic_skills.primitives._helpers import hand_motion_steps

    robot = Mock()
    open_qpos = torch.full((NUM_ENVS, 2), 0.044)
    closed_qpos = torch.zeros(NUM_ENVS, 2)

    def steps(limit: float, requested: int = 5, sample_count: int = 140) -> int:
        robot.get_qvel_limits.return_value = torch.full((NUM_ENVS + 1, 2), limit)
        return hand_motion_steps(
            robot,
            [6, 7],
            open_qpos,
            closed_qpos,
            requested,
            0.04,
            sample_count=sample_count,
        )

    # 44 mm at 0.1 m/s takes 11 control steps of 0.04 s.
    assert steps(0.1) == 12
    # A hand that is fast enough, or unlimited, keeps the requested count.
    assert steps(1.0) == 5
    assert steps(float("inf")) == 5
    assert steps(0.1, requested=20) == 20
    # The hand phase takes at most a quarter of the sample budget.
    assert steps(0.01, sample_count=40) == 10


def _install_pregrasp_wrist(robot: Mock, nominal: torch.Tensor) -> None:
    """Cartesian test arm with a bounded Euler wrist and exact inverse kinematics."""
    from embodichain.utils.math import (
        euler_xyz_from_quat,
        matrix_from_quat,
        quat_from_euler_xyz,
        quat_from_matrix,
    )

    # In the wrist frame the original grasp has yaw -90°, its symmetric side
    # +90°, and the initial yaw ±140°. Opposite initial wrist orientations
    # distinguish the two arms. The two feasible paths travel 230° and 50°.
    frame = nominal @ axis_angle_to_rotation_matrix(
        torch.tensor([0.0, 0.0, math.pi / 2])
    )

    def home_yaw(name: str) -> float:
        return math.radians(-140 if name == "left_arm" else 140)

    def fk(qpos: torch.Tensor, name: str, **_: object) -> torch.Tensor:
        roll, pitch, yaw = qpos[..., 3:].unbind(-1)
        pose = torch.eye(4).expand(*qpos.shape[:-1], 4, 4).clone()
        pose[..., :3, 3] = qpos[..., :3]
        pose[..., :3, :3] = frame @ matrix_from_quat(
            quat_from_euler_xyz(roll, pitch, yaw + home_yaw(name))
        )
        return pose

    def ik(
        pose: torch.Tensor, name: str, **_: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        roll, pitch, yaw = euler_xyz_from_quat(
            quat_from_matrix(frame.T @ pose[:, :3, :3])
        )
        joints = torch.cat(
            (pose[:, :3, 3], torch.stack((roll, pitch, yaw - home_yaw(name)), dim=-1)),
            dim=-1,
        )
        return torch.ones(len(pose), dtype=torch.bool), joints

    robot.compute_fk.side_effect = fk
    robot.compute_batch_fk.side_effect = fk
    robot.compute_ik.side_effect = ik


def _pregrasp_labels(action: AtomicSkill, nominal: torch.Tensor) -> None:
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[:, :3, :3] = nominal
    poses[1:, 0, 3] = 0.015
    poses[2, :3, :2] *= -1
    # Only the original side was certified for rank zero. An arm starting at
    # +140° needs the second grasp's mirrored side to avoid the 230° sweep.
    order = torch.tensor([[[0, -1], [1, 2]]]).expand(NUM_ENVS, -1, -1)
    _GRASP_GENERATORS[id(action)].validated_labels = Mock(
        return_value=(poses, order, "paired")
    )


def _assert_pregrasp_rotation(
    robot: Mock, context: PlanningContext, plan: SkillPlan, arm: str, phase: str
) -> None:
    from embodichain.utils.math import quat_from_matrix

    assert plan.success_all
    ids = robot.get_joint_ids(name=arm)
    # Include the observed initial pose, even when the first command already
    # moves the wrist. For combined pre-grasp/reach phases the final reach is
    # a translation at the same orientation in these fixtures.
    commands = _joint_trajectory(plan).positions[:, : plan.segment(phase).stop, ids]
    path = torch.cat((context.last_qpos[:, None, ids], commands), dim=1)
    # Resolve the direction of joint-linear motion even across a sparse
    # command interval whose wrist displacement exceeds half a revolution.
    midpoints = (path[:, 1:] + path[:, :-1]) / 2
    samples = torch.cat(
        (torch.stack((path[:, :-1], midpoints), dim=2).flatten(1, 2), path[:, -1:]),
        dim=1,
    )
    rotations = robot.compute_batch_fk(qpos=samples, name=arm, to_matrix=True)[
        ..., :3, :3
    ].double()
    delta = quat_from_matrix(rotations[:, :-1].mT @ rotations[:, 1:])
    angles = 2 * torch.atan2(delta[..., :3].norm(dim=-1), delta[..., 3].abs())
    travel_deg = angles.sum(dim=1).rad2deg()
    assert (
        travel_deg <= 180.0 + 1e-4
    ).all(), f"{arm} through {phase}: {travel_deg.tolist()} degrees"
    # A stationary arm cannot pass. Check the endpoint independently so that
    # a curved path to the same pre-grasp is free to use the full 180° budget.
    relative = rotations[:, 0].mT @ rotations[:, -1]
    cos_endpoint = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    torch.testing.assert_close(
        cos_endpoint,
        torch.full_like(cos_endpoint, math.cos(math.radians(50))),
        rtol=0,
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "skill", ["pick_up", "axis_align", "slide", "open_door", "twist"]
)
def test_single_arm_pregrasp_rotation_stays_within_half_turn(skill: str) -> None:
    motion = _motion_generator()
    obj = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    door = _door_affordance()
    context = _context(scene=_target_scene(obj, timestamp=0.0, version=0))
    z = torch.tensor([0.0, 0.0, 1.0])
    direction = (
        torch.tensor([0.0, -1.0, 0.0]) if skill in {"slide", "open_door"} else -z
    )
    nominal = _requested_grasp_rotations(direction)[0]
    if skill == "open_door":
        context = _context(scene=_door_scene(obj))
        action = _bind_action(motion, OpenDoor())
        goal = OpenDoorGoal(
            ObjectSemantics(affordance=door, geometry={}, entity_id=DOOR_ENTITY_ID),
            SceneEntityPose("target"),
            open_fraction=1 / 3,
        )
    elif skill == "slide":
        action = _bind_action(motion, Slide())
        affordance = SlideAffordance(
            mesh_vertices=door.mesh_vertices,
            mesh_triangles=door.mesh_triangles,
            translation_axis=direction,
        )
        goal = SlideGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"), obj
        )
    elif skill == "twist":
        action = _bind_action(motion, Twist())
        affordance = TwistAffordance(
            grasp_position=(0.1, 0.0, 0.0), twist_axis=z, axis_origin=(0.0, 0.0, 0.0)
        )
        nominal = affordance.get_grasp_pose(obj)[0, :3, :3]
        goal = TwistGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"), obj
        )
    elif skill == "axis_align":
        action = _bind_action(motion, AxisAlign())
        affordance = AxisAlignAffordance(internal_axis=z)
        goal = AxisAlignGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target")
        )
    else:
        action = _bind_action(motion, PickUp())
        affordance = AntipodalAffordance(
            mesh_vertices=door.mesh_vertices, mesh_triangles=door.mesh_triangles
        )
        goal = GraspGoal(
            ObjectSemantics(affordance=affordance, geometry={}, entity_id="target"),
            object_pose=obj,
        )
    if skill != "twist":
        _pregrasp_labels(action, nominal)
    _install_pregrasp_wrist(motion.robot, nominal)
    plan = _plan_action(action, _invocation(action, goal, sample_count=90), context)
    _assert_pregrasp_rotation(motion.robot, context, plan, "arm", "approach")


@pytest.mark.parametrize(
    "right_picks", [False, True], ids=["left-to-right", "right-to-left"]
)
@pytest.mark.parametrize(
    "held", [False, True], ids=["pick-and-transfer", "already-held"]
)
def test_handover_pregrasp_rotation_stays_within_half_turn(
    right_picks: bool, held: bool
) -> None:
    motion = _dual_motion_generator()
    action = _bind_action(motion, HandOver())
    semantics, _ = _handover_semantics()
    obj = torch.eye(4).repeat(NUM_ENVS, 1, 1)
    obj[:, 1, 3] = 0.4
    source, receiver = (
        ("right_arm", "left_arm") if right_picks else ("left_arm", "right_arm")
    )
    # A free pickup and transfer approach along +Y. When the source already
    # holds the object, the receiver approaches from its base toward the source.
    horizontal = math.sqrt(3) / 2
    direction = (
        torch.tensor([horizontal if right_picks else -horizontal, 0.0, -0.5])
        if held
        else torch.tensor([0.0, horizontal, -0.5])
    )
    nominal = _requested_grasp_rotations(direction)[0]
    _install_pregrasp_wrist(motion.robot, nominal)
    _pregrasp_labels(action, nominal)
    context = _handover_context(obj)
    if held:
        initial_tcp = motion.robot.compute_fk(
            qpos=context.last_qpos[:, motion.robot.get_joint_ids(name=source)],
            name=source,
        )
        attachment = replace(
            _held(semantics), object_to_eef=pose_inv(obj) @ initial_tcp
        )
        context = _handover_context(
            obj,
            TaskState(
                batch_size=NUM_ENVS, device="cpu", held_objects={source: attachment}
            ),
        )
    binding = (
        _dual_binding(action, "destination", "source")
        if right_picks
        else _dual_binding(action, "source", "destination")
    )
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id="hand_over",
            goal=HandOverGoal(semantics, target_pose=obj),
            binding=binding,
            motion_policy=MotionPolicy(sample_count=90),
            skill_options=HandOverOptions(
                arm_selection="bound", release_at_target=False, hand_interp_steps=2
            ),
        ),
        context,
    )
    if not held:
        _assert_pregrasp_rotation(
            motion.robot, context, plan, source, "pickup_approach"
        )
    _assert_pregrasp_rotation(motion.robot, context, plan, receiver, "receive_approach")


def test_coordinated_pick_pregrasp_rotation_stays_within_half_turn() -> None:
    motion = _dual_motion_generator()
    action = _bind_action(motion, CoordinatedPickment())
    _stub_dual_arm_grasp_poses(action)
    _install_pregrasp_wrist(motion.robot, torch.eye(3))
    obj = torch.eye(4)
    goal = CoordinatedPickGoal(
        ObjectSemantics(
            affordance=AntipodalAffordance(), geometry={}, entity_id="tray"
        ),
        object_initial_pose=obj,
        object_target_pose=obj,
    )
    context = _dual_context()
    plan = _plan_action(
        action,
        SkillInvocation(
            skill_id=action.skill_id,
            goal=goal,
            binding=_dual_binding(action, "left", "right"),
            motion_policy=MotionPolicy(sample_count=90),
        ),
        context,
    )
    for arm in ("left_arm", "right_arm"):
        _assert_pregrasp_rotation(motion.robot, context, plan, arm, "approach")
