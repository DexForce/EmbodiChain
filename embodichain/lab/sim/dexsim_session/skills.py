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

"""Atomic Skills as a DexSim ControlHub controller for one session robot.

:class:`AtomicSkillAdapter` follows DexSim's Policy Adapter protocol. At bind
it binds an EmbodiChain :class:`~embodichain.lab.sim.objects.Robot` to the
session's existing articulation (no spawn configuration is applied) and builds
an :class:`~embodichain.lab.sim.atomic_skills.AtomicSkillEngine` for it.

Each new ``command`` is planned once with ``AtomicSkillEngine.compile`` on the
controller's control grid; the adapter then emits one trajectory sample per
control period and holds the final pose. It stays attached between skills, so
skills can be sent one after another. ``busy()`` is true while a trajectory
plays; ``report()`` gives ``state`` (``idle``, ``running``, ``completed`` once the
last target was sent, or ``failed`` with the planning error), progress and,
once ``completed``, an ``outcome``: the arm's error to the plan's end, each named
object's pose, rotation and rise since the command, its error to an
``object_pose`` goal, and after ``pick_up`` whether it was ``grasped``.
The errors are reported, not judged; only ``grasped`` is a verdict.
:meth:`AtomicSkillAdapter.plan` plans commands from the scene as it is now
without moving (a dry run).

Command ``controls``::

    {"skill": "move_end_effector", "goal": {"pose": <4x4 world pose>}}
    {"skill": "move_end_effector", "goal": {"offset": [dx, dy, dz]}}
    {"skill": "move_joints", "goal": {"target": [q1, ..., qn]}}
    {"skill": "pick_up", "goal": {"object": "<rigid body path>"}}
    {"skill": "place", "goal": {"pose": <4x4 world pose> | "offset": [...]}}
    {"skill": "place", "goal": {"object": "<path>", "object_pose": <4x4 world pose>}}
    {"skill": "move_held_object", "goal": {"object": "<path>", "object_pose": <4x4>}}
    {"skill": "axis_align", "goal": {"object": "<path>", "axis": [0, 0, 1]},
     "options": {"target_axis": [0, 0, 1]}}
    {"skill": "push_object", "goal": {"object": "<path>", "offset": [dx, dy]}}

Unknown skills and goal keys are rejected; :func:`skill_fields` lists each
skill's goal keys and options.

``goal.poses`` / ``goal.targets`` give waypoint lists. Each skill may also
carry ``options`` (the skill's options dataclass fields) and
``motion_policy`` (:class:`~embodichain.lab.sim.atomic_skills.MotionPolicy`
fields); adapter ``config["motion_policy"]`` supplies defaults.

``pick_up`` reads the object's current pose from the session Scene when it
plans. Its grasp is, in order of precedence: ``goal.grasp_pose`` (4x4 world
end-effector pose), ``goal.grasp_offset`` (4x4 object-to-end-effector
transform in the object's frame relabelled by :func:`relabel_up`, so a lying
object is grasped from its top face as an upright one would be), or the object's centre with the current end-effector orientation,
shifted by ``goal.offset`` (world). ``place`` gives the end-effector release
pose, or the held object's target ``object_pose``, which is carried there with
the object-to-end-effector transform the task state recorded at ``pick_up``
(or the current one when it was not picked by this adapter). Grasp sampling from object meshes is not connected. The symbolic task
state (which object is held) carries from one command to the next and is
cleared on reset; it is planned, not physically verified.

Adapter configuration: ``robot_cfg`` (registry ID) with optional ``variant``,
or ``robot_cfg_factory`` (``module:function`` returning a ``RobotCfg``) with
or neither: the scene robot's own URDF with
``arm_joints`` (arm joint names), ``end_link`` (link the arm IK targets) and
``gripper.joints``; ``planner`` (``trapezoidal``, ``toppra`` or ``curobo``);
the ``arm`` motion part and ``eef`` gripper part, with
``gripper: {open: [...], grasp: [...]}`` joint commands, required by
``pick_up``/``place``; optional ``arm_limits`` (``[[low, high], ...]`` per arm
joint, passed to the IK as user joint limits); and ``device``. Every dynamic rigid body and
single-link articulation of the Scene at bind is observable by ``object`` path.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import importlib
import inspect
import textwrap
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp

from dexsim.kit.motion_policy import JointCommand, PolicyOutput

from embodichain.compute.kinematics import heading_rotation
from embodichain.lab.sim.affordance.interactions import Affordance, AxisAlignAffordance
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    ControlPartCommandProfile,
    EndEffectorPoseGoal,
    GraspGoal,
    MotionPolicy,
    ObjectSemantics,
    PickUpOptions,
    PlaceGoal,
    PlaceOptions,
    RigidObjectSceneProvider,
)
from embodichain.lab.sim.atomic_skills.primitives.axis_align import (
    AxisAlignGoal,
    AxisAlignOptions,
)
from embodichain.lab.sim.atomic_skills.primitives.move_held_object import (
    HeldObjectPoseGoal,
    MoveHeldObjectOptions,
)
from embodichain.lab.sim.atomic_skills.primitives.move_end_effector import (
    MoveEndEffectorOptions,
)
from embodichain.lab.sim.atomic_skills.primitives.move_joints import (
    JointPositionGoal,
    MoveJointsOptions,
)
from embodichain.lab.sim.atomic_skills.primitives.push_object import (
    PushObjectGoal,
    PushObjectOptions,
)
from embodichain.lab.sim.dexsim_session.capabilities import ground_skill
from embodichain.lab.sim.motion.motion_generator import MotionGenCfg, MotionGenerator
from embodichain.lab.sim.motion.planners import (
    CuroboPlannerCfg,
    ToppraPlannerCfg,
    TrapezoidalPlannerCfg,
)
from embodichain.lab.sim.objects import Robot
from embodichain.robot_registry import resolve_robot_cfg

if TYPE_CHECKING:
    from dexsim.kit.motion_policy import (
        AdapterRequest,
        EvaluationFrame,
        PolicyContext,
    )

    from embodichain.lab.sim.atomic_skills import CompiledTrajectory
    from embodichain.lab.sim.cfg import RobotCfg

__all__ = [
    "AtomicSkillAdapter",
    "SessionRigidObject",
    "assemble_robot_urdf",
    "bind_session_robot",
    "resolve_session_robot_cfg",
    "session_rigid_objects",
    "skill_fields",
]

# Control parts the adapter plans with: the arm and its gripper.
_ARM, _EEF = "arm", "eef"

_PLANNERS = {
    "trapezoidal": TrapezoidalPlannerCfg,
    "toppra": ToppraPlannerCfg,
    "curobo": CuroboPlannerCfg,
}


def resolve_session_robot_cfg(
    robot_cfg: str | None = None,
    *,
    variant: str | None = None,
    factory: str | None = None,
) -> RobotCfg:
    """Resolve a robot configuration from the registry or a factory.

    Args:
        robot_cfg: Robot registry ID.
        variant: Optional registry variant.
        factory: ``module:function`` returning a ``RobotCfg`` (e.g. a robot with
            a mounted gripper); used instead of ``robot_cfg``.
    """
    if factory is not None:
        module, name = factory.rsplit(":", 1)
        return getattr(importlib.import_module(module), name)()
    return resolve_robot_cfg(robot_cfg, variant=variant)


def assemble_robot_urdf(cfg: RobotCfg) -> str:
    """Return the URDF a session should load for ``cfg``, assembling it if needed.

    Robots with components (e.g. an arm plus a mounted gripper) are assembled
    the way a SimulationManager would before spawning them.
    """
    if cfg.urdf_cfg is not None:
        return cfg.urdf_cfg.assemble_urdf()
    return cfg.fpath


def bind_session_robot(
    scene: Any,
    path: str,
    robot_cfg: str | RobotCfg,
    *,
    variant: str | None = None,
    device: str | torch.device = "cpu",
) -> Robot:
    """Bind an EmbodiChain Robot to an articulation another owner spawned.

    Args:
        scene: Finalized DexSim Scene, e.g. a Runtime session's ``context.scene``.
        path: Articulation path in ``scene``.
        robot_cfg: Robot registry ID, or a ``RobotCfg``, whose control parts and
            solvers apply.
        variant: Optional registry variant.
        device: Torch device of the robot facade.

    Returns:
        A Robot reading and commanding the existing articulation.
    """
    # A SimulationManager initializes Warp before its World exists; solvers
    # such as the UR IK kernels rely on it. A borrowed World has no manager.
    wp.init()
    if isinstance(robot_cfg, str):
        robot_cfg = resolve_robot_cfg(robot_cfg, variant=variant)
    robot = Robot(robot_cfg, torch.device(device))
    robot.bind_existing(scene, [scene.get_articulation(path)])
    return robot


class SessionRigidObject:
    """A movable DexSim object seen as an Atomic Skill scene entity."""

    def __init__(self, uid: str, pose: Any, device: torch.device) -> None:
        self.uid = uid
        self.device = device
        self.pose = pose

    def get_local_pose(self, to_matrix: bool = False) -> torch.Tensor:
        pose = torch.as_tensor(np.asarray(self.pose), device=self.device)
        return pose.to(torch.float32).reshape(1, 4, 4)


def session_rigid_objects(
    scene: Any, device: str | torch.device = "cpu"
) -> dict[str, SessionRigidObject]:
    """Dynamic rigid bodies and single-link articulations of ``scene``, keyed
    by path."""
    from dexsim.scene import SpawnedArticulation, SpawnedRigidBody

    return {
        handle.path: SessionRigidObject(
            handle.path, handle.get_world_pose(), torch.device(device)
        )
        for handle in scene.handles.values()
        if (
            isinstance(handle, SpawnedRigidBody)
            and handle.has_physical_shape()
            and handle.get_actor_type().name == "DYNAMIC"
        )
        or (isinstance(handle, SpawnedArticulation) and handle.get_dof() == 0)
    }


class AtomicSkillAdapter:
    """Move a robot arm with planned Atomic Skills: ``move_end_effector``,
    ``move_joints``, ``pick_up`` and ``place``. Each command is planned once
    (IK and trajectory) and played on the control grid,
    and ``report()["state"]`` reports ``running``, ``completed`` or ``failed``.

    Configuration, ``controls`` and status fields are described in the module
    documentation.
    """

    observe_objects = True

    def __init__(self, request: AdapterRequest) -> None:
        config = dict(request.config)
        self.robot_cfg = config.get("robot_cfg")
        self.variant = config.get("variant")
        self.robot_cfg_factory = config.get("robot_cfg_factory")
        self.arm_joints = config.get("arm_joints")
        self.end_link = config.get("end_link")
        self.arm_limits = config.get("arm_limits")
        self.planner = str(config.get("planner", "trapezoidal"))
        self.gripper = config.get("gripper")
        self.device = torch.device(str(config.get("device", "cpu")))
        self.default_motion_policy = dict(
            config.get("motion_policy", {"strategy": "motion_gen"})
        )
        self.robot: Robot | None = None
        self.engine: AtomicSkillEngine | None = None

    def setup(self, context: PolicyContext) -> None:
        self.context = context
        self.joint_names = context.robot.joint_names

    def bind(self, scene: Any) -> None:
        path = self.context.robot.path
        if self.robot_cfg is None and self.robot_cfg_factory is None:
            cfg = self._scene_robot_cfg(path)
        else:
            cfg = resolve_session_robot_cfg(
                self.robot_cfg,
                variant=self.variant,
                factory=self.robot_cfg_factory,
            )
        self.robot = bind_session_robot(scene, path, cfg, device=self.device)
        planner_cfg = _PLANNERS[self.planner](robot_uid=self.robot.uid)
        self.objects = session_rigid_objects(scene, self.device)
        self.scene = scene
        profiles = None
        if self.gripper is not None:
            profiles = {
                _EEF: ControlPartCommandProfile.joint_positions(
                    open=torch.as_tensor(self.gripper["open"], dtype=torch.float32),
                    grasp=torch.as_tensor(self.gripper["grasp"], dtype=torch.float32),
                )
            }
        self.engine = AtomicSkillEngine(
            motion_generator=MotionGenerator(
                MotionGenCfg(planner_cfg=planner_cfg), robot=self.robot
            ),
            control_profiles=profiles,
            scene_provider=(
                RigidObjectSceneProvider(self.objects) if self.objects else None
            ),
        )
        names = list(self.robot.joint_names)
        self.order = [names.index(name) for name in self.joint_names]
        fingers = self.gripper and (
            self.gripper.get("joints") or self.robot.control_parts[_EEF]
        )
        self.fingers = [self.joint_names.index(n) for n in fingers or []]

    def reset(self, frame: EvaluationFrame) -> None:
        # -1 makes a command sent before this episode start at the first infer.
        self.revision = -1
        self.trajectory: np.ndarray | None = None
        self.cursor = 0
        self.length = 0
        self.state = "idle"
        self.skill: str | None = None
        self.error: str | None = None
        self.task = None
        self.projected_task = None
        self.goal: Mapping[str, Any] = {}
        self.start_poses: dict[str, np.ndarray] = {}
        self.outcome: dict[str, Any] | None = None

    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        self._observe(frame)
        revision = frame.task_state["controls_revision"]
        if revision != self.revision:
            self.revision = revision
            self.outcome = None
            if frame.controls:
                self._start(frame.controls)
        if self.trajectory is None:
            target = frame.robot_state.target_qpos  # hold
        else:
            target = self.trajectory[self.cursor]
            self.cursor += 1
            if self.cursor == len(self.trajectory):
                self.trajectory = None
        return PolicyOutput(JointCommand(self.joint_names, position=target))

    def after_step(self) -> None:
        if self.state != "running" or self.trajectory is not None:
            return
        robot = self.scene.get_articulation(self.context.robot.path)
        qpos = np.asarray(robot.get_current_qpos())
        poses = {
            path: np.asarray(self.scene.handles[path].get_world_pose())
            for path in self.start_poses
        }
        self.outcome = self._outcome(qpos, poses)
        if self.outcome.get("grasped") is not False:
            self.task = self.projected_task
        self.projected_task = None
        self.state = "completed"

    def metrics(self) -> dict[str, float]:
        return {}

    def busy(self) -> bool:
        return self.state == "running"

    def report(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "skill": self.skill,
            "object_paths": list(self.start_poses),
            "revision": self.revision,
            "progress": [self.cursor, self.length],
            "error": self.error,
            "outcome": self.outcome,
        }

    def close(self) -> None:
        self.engine = None
        self.robot = None

    # ------------------------------------------------------------------
    def _scene_robot_cfg(self, path: str) -> RobotCfg:
        """Configure the scene's own URDF from ``arm_joints``, ``end_link`` and
        ``gripper.joints``, with a generic IK solver for the arm."""
        from embodichain.lab.sim.cfg import RobotCfg
        from embodichain.lab.sim.motion.solvers import PytorchSolverCfg

        if not self.arm_joints or not self.end_link:
            raise ValueError("Without robot_cfg, set arm_joints and end_link")
        parts = {_ARM: list(self.arm_joints)}
        if self.gripper is not None and "joints" in self.gripper:
            parts[_EEF] = list(self.gripper["joints"])
        return RobotCfg(
            uid=path.rsplit("/", 1)[-1],
            control_parts=parts,
            solver_cfg={
                _ARM: PytorchSolverCfg(
                    end_link_name=self.end_link,
                    root_link_name=self.context.robot.root_name,
                    user_qpos_limits=self.arm_limits,
                )
            },
        )

    def _observe(self, frame: EvaluationFrame) -> None:
        """Refresh tracked object poses from the frame's ``objects``."""
        for path, entry in frame.observation["objects"].items():
            if path in self.objects:
                self.objects[path].pose = entry["pose"]

    def _start(self, controls: Mapping[str, Any]) -> None:
        self.skill = controls.get("skill")
        self.goal = controls.get("goal", {})
        self.trajectory, self.cursor, self.length = None, 0, 0
        self.projected_task = None
        self.start_poses = {}
        path = self.goal.get("object")
        if path in self.objects:
            self.start_poses[path] = np.asarray(self.objects[path].pose)
        try:
            compiled, self.goal = self._plan(controls)
        except Exception as exc:
            self.state = "failed"
            self.error = f"{type(exc).__name__}: {exc}"
            return
        self.projected_task = compiled.projected_context.task
        positions = compiled.trajectory.positions[0].detach().cpu().numpy()
        self.trajectory = positions[:, self.order].astype(np.float32)
        self.final = self.trajectory[-1]
        self.length = len(self.trajectory)
        self.state = "running"
        self.error = None

    def plan(self, controls: Mapping[str, Any]) -> dict[str, Any]:
        """Plan one command from the current scene without replacing the motion."""
        poses = {path: obj.pose for path, obj in self.objects.items()}
        try:
            for path, obj in self.objects.items():
                obj.pose = self.scene.handles[path].get_world_pose()
            self._plan(controls)
        except Exception as exc:
            return {"planned": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            for path, pose in poses.items():
                self.objects[path].pose = pose
        return {"planned": True, "error": None}

    def _plan(
        self, controls: Mapping[str, Any]
    ) -> tuple[CompiledTrajectory, Mapping[str, Any]]:
        context = self.engine.initial_context(
            task=self.task, control_dt=self.context.policy_dt
        )
        self.planning_qpos = context.robot.qpos
        self.planning_task = context.task
        request = ground_skill(self.scene, controls)
        compiled = self.engine.compile([self._invocation(request)], context)
        if not bool(compiled.plan_success.all()):
            raise RuntimeError(f"{request['skill']}: {_failure(compiled)}")
        return compiled, request.get("goal", {})

    def _outcome(
        self, qpos: np.ndarray, poses: Mapping[str, np.ndarray]
    ) -> dict[str, Any]:
        """The finished command against the scene: how far the arm stopped from
        the plan's end, where the commanded object is, the error to an
        ``object_pose`` goal, and for a pick whether the object came up
        (risen 1 cm) in a gripper that closed on it (stopped 2 mm short)."""
        arm = [i for i in range(len(self.final)) if i not in self.fingers]
        joint_error = float(np.abs(qpos[arm] - self.final[arm]).max())
        objects = {}
        path = self.goal.get("object")
        if path in self.start_poses:
            pose = poses[path]
            entry = objects[path] = {
                "pose": np.round(pose.astype(float), 4).tolist(),
                "rotation_deg": round(
                    float(
                        np.degrees(
                            np.arccos(
                                np.clip(
                                    (
                                        np.trace(
                                            self.start_poses[path][:3, :3].T
                                            @ pose[:3, :3]
                                        )
                                        - 1
                                    )
                                    / 2,
                                    -1,
                                    1,
                                )
                            )
                        )
                    ),
                    1,
                ),
                "risen": round(float(pose[2, 3] - self.start_poses[path][2, 3]), 4),
            }
            if "object_pose" in self.goal:
                target = np.asarray(self.goal["object_pose"])
                entry["position_error"] = round(
                    float(np.linalg.norm(pose[:3, 3] - target[:3, 3])), 4
                )
                cos = (np.trace(target[:3, :3].T @ pose[:3, :3]) - 1) / 2
                entry["angle_error_deg"] = round(
                    float(np.degrees(np.arccos(np.clip(cos, -1, 1)))), 2
                )
        result: dict[str, Any] = {
            "joint_error": round(joint_error, 4),
            "objects": objects,
        }
        if self.skill == "pick_up" and path in objects:
            risen = objects[path]["risen"]
            result["grasped"] = risen >= 0.01
            if self.gripper:
                short = float(np.abs(qpos[self.fingers] - self.gripper["grasp"]).max())
                result["grasped"] &= short > 0.002
                result["gripper_short_of_closed"] = round(short, 4)
        return result

    def _invocation(self, request: Mapping[str, Any]):
        """Build one invocation; ``_<skill>`` turns the goal into typed values."""
        skill = str(request["skill"])
        if skill not in _OPTIONS:
            raise ValueError(f"unknown skill {skill!r}; has {sorted(_OPTIONS)}")
        goal = dict(request.get("goal", {}))
        unknown = sorted(set(goal) - set(_GOAL_KEYS[skill]))
        if unknown:
            raise ValueError(
                f"{skill}: unknown goal keys {unknown}; has {sorted(_GOAL_KEYS[skill])}"
            )
        options = request.get("options", {})
        for key in _ADAPTER_OWNED_OPTIONS:
            if key in options:
                raise ValueError(f"{skill}: options.{key} is set by the adapter")
        goal_value, skill_options = getattr(self, f"_{skill}")(
            goal, _tensor_options(_OPTIONS[skill], options)
        )
        parts = {"motion": _ARM}
        if skill != "move_end_effector" and skill != "move_joints":
            parts["grasp"] = _EEF
        policy = self.default_motion_policy.copy()
        if skill == "push_object":
            policy["strategy"] = "ik_interp"
        policy.update(request.get("motion_policy", {}))
        return self.engine.make_invocation(
            skill,
            goal_value,
            control_parts={"primary": parts},
            motion_policy=MotionPolicy(**policy),
            skill_options=skill_options,
        )

    def _move_end_effector(self, goal, options):
        return EndEffectorPoseGoal(self._pose_goal(goal)), MoveEndEffectorOptions(
            **options
        )

    def _move_joints(self, goal, options):
        return JointPositionGoal(self._joint_goal(goal)), MoveJointsOptions(**options)

    def _held_grasp(self, path: str) -> torch.Tensor | None:
        for held in self.planning_task.held_objects.values():
            if held.semantics.entity_id == path:
                return held.object_to_eef
        return None

    def _place(self, goal, options):
        if "object_pose" not in goal:
            return PlaceGoal(self._pose_goal(goal)), PlaceOptions(**options)
        # Carry the held object to ``object_pose`` with the grasp the task state
        # records for it, or the current one when no pick recorded it.
        path = str(goal["object"])
        held = self._held_grasp(path)
        if held is not None:
            object_to_eef = held.reshape(-1, 4, 4)[0].to(self.device)
        else:
            item = torch.as_tensor(
                np.asarray(self.objects[path].pose), dtype=torch.float32
            )
            object_to_eef = (
                torch.linalg.inv(item.to(self.device)) @ self._planning_pose()[0]
            )
        object_pose = torch.as_tensor(
            np.asarray(goal["object_pose"]), dtype=torch.float32
        )
        pose = object_pose.to(self.device) @ object_to_eef
        return PlaceGoal(pose.reshape(1, 1, 4, 4)), PlaceOptions(**options)

    def _semantics(self, goal: Mapping[str, Any]) -> ObjectSemantics:
        """The goal object as an Atomic Skill entity, labelled ``goal.label`` or its path."""
        path = str(goal["object"])
        label = str(goal.get("label", path))
        return ObjectSemantics(
            affordance=Affordance(object_label=label),
            geometry={},
            entity_id=path,
            label=label,
        )

    def _push_object(self, goal, options):
        """Push to ``goal.object_pose`` or by ``goal.offset``; without ``contact_distance``
        the fingers start just behind the object's bounding box along the push."""
        path = str(goal["object"])
        start = self.objects[path].get_local_pose(to_matrix=True)[0].cpu()
        if "object_pose" in goal:
            target = torch.as_tensor(
                np.asarray(goal["object_pose"]), dtype=torch.float32
            )
        else:
            target = start.clone()
            rotation = start[:3, :3] @ relabel_up(start)[:3, :3]
            target[:3, :3] = heading_rotation(rotation)
            target[:2, 3] += torch.as_tensor(goal["offset"][:2], dtype=target.dtype)
        push = (target[:2, 3] - start[:2, 3]).numpy()
        if "contact_distance" not in options and np.linalg.norm(push) > 1e-6:
            from dexsim.models import AABBPolicy

            # Start the closed fingers _PUSH_START_GAP behind the object's world bounding box
            # along the push, and go _PUSH_OVERSHOOT past the target to make up the travel lost at contact.
            box = np.asarray(
                self.scene.handles[path].get_aabb_attr(AABBPolicy.USE_PHYSIC_BODY),
                dtype=float,
            ).reshape(2, 3)[:, :2]
            corners = np.array([[box[i, 0], box[j, 1]] for i in (0, 1) for j in (0, 1)])
            behind = (start[:2, 3].numpy() - corners) @ (push / np.linalg.norm(push))
            options = {
                "contact_distance": float(behind.max()) + _PUSH_START_GAP,
                "push_overshoot": _PUSH_OVERSHOOT,
                **options,
            }
        return PushObjectGoal(
            self._semantics(goal), target_pose=target.to(self.device).unsqueeze(0)
        ), PushObjectOptions(**options)

    def _pick_up(
        self, goal: Mapping[str, Any], options: dict[str, Any]
    ) -> tuple[GraspGoal, PickUpOptions]:
        path = str(goal["object"])
        semantics = self._semantics(goal)
        if "grasp_pose" in goal:
            pose = torch.as_tensor(np.asarray(goal["grasp_pose"]), dtype=torch.float32)
            return (
                GraspGoal(semantics, grasp_xpos=pose.to(self.device).unsqueeze(0)),
                PickUpOptions(**options),
            )
        if "grasp_offset" in goal:
            object_to_eef = torch.as_tensor(
                np.asarray(goal["grasp_offset"]), dtype=torch.float32
            )
            # An object lying on another face is grasped as if that face were its bottom.
            pose = self.objects[path].get_local_pose(to_matrix=True)[0]
            object_to_eef = relabel_up(pose).cpu() @ object_to_eef
        else:
            # Grasp at the object's centre with the current gripper orientation.
            object_pose = self.objects[path].get_local_pose(to_matrix=True)[0]
            eef = self._planning_pose()
            grasp = eef[0].clone().to(object_pose)
            grasp[:3, 3] = object_pose[:3, 3] + torch.as_tensor(
                goal.get("offset", (0.0, 0.0, 0.0)),
                dtype=grasp.dtype,
                device=grasp.device,
            )
            object_to_eef = torch.linalg.inv(object_pose) @ grasp
        return GraspGoal(semantics), PickUpOptions(
            **options, fixed_object_to_eef=object_to_eef.to(self.device)
        )

    def _move_held_object(self, goal, options):
        """Carry the held object to ``goal.object_pose`` without releasing it."""
        pose = torch.as_tensor(np.asarray(goal["object_pose"]), dtype=torch.float32)
        return HeldObjectPoseGoal(
            pose.to(self.device).unsqueeze(0),
            world_yaw_free=bool(goal.get("yaw_free", False)),
            object_id=str(goal["object"]),
        ), MoveHeldObjectOptions(**options)

    def _axis_align(self, goal, options):
        """Align local ``goal.axis`` with world-space ``options.target_axis``."""
        if "axis" not in goal or "target_axis" not in options:
            raise ValueError("axis_align requires goal.axis and options.target_axis")
        path = str(goal["object"])
        object_pose = self.objects[path].get_local_pose(to_matrix=True)[0]
        if "grasp_offset" in goal:
            offset = torch.as_tensor(
                np.asarray(goal["grasp_offset"]), dtype=torch.float32
            )
            grasp = object_pose @ relabel_up(object_pose) @ offset.to(object_pose)
        else:
            grasp = self._planning_pose()[0].clone().to(object_pose)
            grasp[:3, 3] = object_pose[:3, 3]
        affordance = AxisAlignAffordance(
            object_label=path,
            internal_axis=torch.as_tensor(goal["axis"], dtype=torch.float32),
        )
        semantics = ObjectSemantics(
            affordance=affordance, geometry={}, entity_id=path, label=path
        )
        return AxisAlignGoal(semantics, grasp_xpos=grasp.to(self.device)), (
            AxisAlignOptions(**options)
        )

    def _planning_pose(self) -> torch.Tensor:
        """End-effector pose where the skill being planned starts."""
        ids = self.robot.get_joint_ids(name=_ARM)
        qpos = self.planning_qpos[:, ids]
        return self.robot.compute_fk(qpos, name=_ARM, to_matrix=True)

    def _pose_goal(self, goal: Mapping[str, Any]) -> torch.Tensor:
        """World-frame ``pose``/``poses``, or an ``offset`` of the current pose."""
        if "offset" in goal:
            pose = self._planning_pose().clone()
            pose[:, :3, 3] += torch.as_tensor(
                goal["offset"], dtype=pose.dtype, device=pose.device
            )
            return pose
        poses = goal["poses"] if "poses" in goal else [goal["pose"]]
        value = torch.as_tensor(np.asarray(poses), dtype=torch.float32)
        return value.to(self.device).unsqueeze(0)  # (1, N, 4, 4)

    def _joint_goal(self, goal: Mapping[str, Any]) -> torch.Tensor | str:
        target = goal["targets"] if "targets" in goal else goal["target"]
        if isinstance(target, str):
            return target
        value = torch.as_tensor(np.asarray(target), dtype=torch.float32)
        return value.to(self.device).unsqueeze(0)


_ADAPTER_OWNED_OPTIONS = {"fixed_object_to_eef"}
_OPTIONS = {
    "move_end_effector": MoveEndEffectorOptions,
    "move_joints": MoveJointsOptions,
    "pick_up": PickUpOptions,
    "place": PlaceOptions,
    "move_held_object": MoveHeldObjectOptions,
    "axis_align": AxisAlignOptions,
    "push_object": PushObjectOptions,
}
# Push defaults (m): the closed fingers start this far behind the object, and go
# this far past the target (the travel measured lost at contact).
_PUSH_START_GAP = 0.02
_PUSH_OVERSHOOT = 0.015
# Goal keys each skill reads, with what each means (see the module documentation).
# "End-effector" is the adapter's ``end_link``, not a tool centre beyond it.
_GOAL_KEYS = {
    "move_end_effector": {
        "pose": "4x4 world pose (m) of the end-effector to move to",
        "poses": "list of 4x4 world end-effector poses, visited in order",
        "offset": "[dx, dy, dz] world translation (m) from the current end-effector pose; orientation kept",
    },
    "move_joints": {
        "target": "arm joint positions (rad, or m for prismatic joints) in arm_joints order",
        "targets": "list of arm joint position waypoints, visited in order",
    },
    "pick_up": {
        "object": "scene path of the rigid body to pick up",
        "label": "semantic label of the held object (default: object)",
        "grasp_pose": "4x4 world end-effector pose to grasp at; overrides grasp_offset and offset",
        "grasp_offset": "4x4 end-effector pose in the object's frame, its axis nearest world up taken as +z "
        "(object world pose @ that relabelling @ grasp_offset = end-effector world pose); its translation "
        "is in metres along those axes",
        "offset": "[dx, dy, dz] world shift (m) of the end-effector from the object's centre, "
        "keeping the current end-effector orientation (when no grasp_pose/grasp_offset)",
    },
    "place": {
        "object": "scene path of the held object (with object_pose)",
        "object_pose": "4x4 world pose to carry the held object to, with the grasp recorded at pick",
        "pose": "4x4 world end-effector pose to release at",
        "poses": "list of 4x4 world end-effector poses; released at the last",
        "offset": "[dx, dy, dz] world translation (m) of the release pose from the current end-effector pose",
    },
    "move_held_object": {
        "object": "scene path of the held object",
        "object_pose": "4x4 world pose to carry the held object to; its orientation is followed exactly",
        "yaw_free": "allow the final world yaw to differ when the exact one is unreachable (default false)",
    },
    "axis_align": {
        "object": "scene path of the rigid body to grasp at its centre and turn",
        "axis": "Required local axis [x, y, z] to align with options.target_axis",
        "grasp_offset": "4x4 end-effector pose in the object's frame, its axis nearest world up taken as +z "
        "(default: the object's centre with the current end-effector orientation)",
    },
    "push_object": {
        "object": "scene path of the rigid body to push along the support plane",
        "label": "semantic label of the pushed object (default: object)",
        "object_pose": "4x4 world pose to push the object to; its x axis sets the contact frame's heading",
        "offset": "[dx, dy] world shift (m) of the object from where it is now",
    },
}


def relabel_up(pose: torch.Tensor) -> torch.Tensor:
    """4x4 relabelling the object's axes so the one nearest world up becomes local +z."""
    up = int(pose[2, :3].abs().argmax())
    relabel = torch.zeros(4, 4, dtype=pose.dtype, device=pose.device)
    relabel[up, 2] = 1.0 if pose[2, up] >= 0 else -1.0
    relabel[(up + 1) % 3, 0] = 1.0
    relabel[:3, 1] = torch.linalg.cross(relabel[:3, 2], relabel[:3, 0])
    relabel[3, 3] = 1.0
    return relabel


def _tensor_options(cls: type, options: Mapping[str, Any]) -> dict[str, Any]:
    """Options with sequences given for tensor fields (e.g. ``approach_direction``) as tensors."""
    tensors = {f.name for f in dataclasses.fields(cls) if "Tensor" in str(f.type)}
    return {
        key: (
            torch.as_tensor(value, dtype=torch.float32)
            if key in tensors and isinstance(value, (list, tuple))
            else value
        )
        for key, value in options.items()
    }


def skill_fields(skill: str) -> dict[str, Any]:
    """A skill's goal keys, options and applicable defaults."""
    docs = _option_docs(_OPTIONS[skill])
    options = {}
    for field in dataclasses.fields(_OPTIONS[skill]):
        if not field.init or field.name in _ADAPTER_OWNED_OPTIONS:
            continue
        if skill == "axis_align" and field.name == "target_axis":
            options[field.name] = {"doc": "Required world-frame axis [x, y, z]"}
            continue
        if skill == "push_object" and field.name == "contact_distance":
            options[field.name] = {
                "doc": (
                    "Initial distance behind the object (m). For XY displacement > 1e-6 m, "
                    "defaults to the rear extent of the world-space collision AABB "
                    "projected from the object origin opposite the push direction "
                    f"plus {_PUSH_START_GAP} m. "
                    f"Otherwise defaults to {field.default} m."
                )
            }
            continue
        if skill == "push_object" and field.name == "push_overshoot":
            options[field.name] = {
                "doc": (
                    "Extra end-effector travel beyond the target displacement (m). "
                    f"Defaults to {_PUSH_OVERSHOOT} m when contact_distance is omitted "
                    f"and XY displacement > 1e-6 m, otherwise {field.default} m."
                )
            }
            continue
        if field.default is not dataclasses.MISSING:
            value = field.default
        elif field.default_factory is not dataclasses.MISSING:
            value = field.default_factory()
        else:
            continue
        if isinstance(value, torch.Tensor):
            value = value.tolist()
        if value is None or isinstance(value, (bool, int, float, str, list)):
            options[field.name] = {"default": value, "doc": docs.get(field.name, "")}
    return {"goal": dict(sorted(_GOAL_KEYS[skill].items())), "options": options}


@functools.cache
def _option_docs(cls: type) -> dict[str, str]:
    """The docstring under each field of an options dataclass and its bases."""
    docs = {}
    for klass in reversed(cls.__mro__):
        if not dataclasses.is_dataclass(klass):
            continue
        body = ast.parse(textwrap.dedent(inspect.getsource(klass))).body[0].body
        for node, after in zip(body, body[1:]):
            if (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and isinstance(after, ast.Expr)
                and isinstance(after.value, ast.Constant)
                and isinstance(after.value.value, str)
            ):
                docs[node.target.id] = " ".join(after.value.value.split())
    return docs


def _failure(compiled: Any) -> str:
    messages = []
    for plan in compiled.skill_plans:
        diagnostics = plan.diagnostics
        if diagnostics.failure is not None:
            messages.append(f"{plan.skill_id}: {diagnostics.failure}")
        messages.extend(diagnostics.messages)
    return "; ".join(messages) or "planning failed"
