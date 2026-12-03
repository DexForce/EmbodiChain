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
plays; ``report()`` gives ``state`` (``idle``, ``running``, ``done`` once the
last target was sent, or ``failed`` with the planning error) and progress.
Neither checks the physical outcome; read the object state for that.

Command ``controls``::

    {"skill": "move_end_effector", "goal": {"pose": <4x4 world pose>}}
    {"skill": "move_end_effector", "goal": {"offset": [dx, dy, dz]}}
    {"skill": "move_joints", "goal": {"target": [q1, ..., qn]}}
    {"skill": "pick_up", "goal": {"object": "<rigid body path>"}}
    {"skill": "place", "goal": {"pose": <4x4 world pose> | "offset": [...]}}
    {"skill": "place", "goal": {"object": "<path>", "object_pose": <4x4 world pose>}}
    {"skills": [<skill>, <skill>, ...]}   # planned as one sequence

``goal.poses`` / ``goal.targets`` give waypoint lists. Each skill may also
carry ``options`` (the skill's options dataclass fields) and
``motion_policy`` (:class:`~embodichain.lab.sim.atomic_skills.MotionPolicy`
fields); adapter ``config["motion_policy"]`` supplies defaults.

``pick_up`` reads the object's current pose from the session Scene when it
plans. Its grasp is, in order of precedence: ``goal.grasp_pose`` (4x4 world
end-effector pose), ``goal.grasp_offset`` (4x4 object-to-end-effector
transform), or the object's centre with the current end-effector orientation,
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
``pick_up``/``place``; and ``device``. Every dynamic rigid body and
single-link articulation of the Scene at bind is observable by ``object`` path.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp

from dexsim.kit.motion_policy import JointCommand, PolicyOutput

from embodichain.lab.sim.affordance.interactions import Affordance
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
from embodichain.lab.sim.atomic_skills.primitives.move_end_effector import (
    MoveEndEffectorOptions,
)
from embodichain.lab.sim.atomic_skills.primitives.move_joints import (
    JointPositionGoal,
    MoveJointsOptions,
)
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

    from embodichain.lab.sim.cfg import RobotCfg

__all__ = [
    "AtomicSkillAdapter",
    "SessionRigidObject",
    "assemble_robot_urdf",
    "bind_session_robot",
    "resolve_session_robot_cfg",
    "session_rigid_objects",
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
    ``move_joints``, ``pick_up`` and ``place``, alone or as a sequence; each
    command is planned once (IK and trajectory) and played on the control grid,
    and ``report()["state"]`` reports ``running``, ``done`` or ``failed``.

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

    def reset(self, frame: EvaluationFrame) -> None:
        # -1 makes a command sent before this episode start at the first infer.
        self.revision = -1
        self.trajectory: np.ndarray | None = None
        self.cursor = 0
        self.length = 0
        self.state = "idle"
        self.skills: list[str] = []
        self.error: str | None = None
        self.task = None  # symbolic TaskState projected by the last plan

    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        self._observe(frame)
        revision = frame.task_state["controls_revision"]
        if revision != self.revision:
            self.revision = revision
            if frame.controls:
                self._start(frame.controls)
        if self.trajectory is None:
            target = frame.robot_state.target_qpos  # hold
        else:
            target = self.trajectory[self.cursor]
            self.cursor += 1
            if self.cursor == len(self.trajectory):
                self.trajectory = None
                self.state = "done"
        return PolicyOutput(JointCommand(self.joint_names, position=target))

    def metrics(self) -> dict[str, float]:
        return {}

    def busy(self) -> bool:
        return self.state == "running"

    def report(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "skills": self.skills,
            "revision": self.revision,
            "progress": [self.cursor, self.length],
            "error": self.error,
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
                )
            },
        )

    def _observe(self, frame: EvaluationFrame) -> None:
        """Refresh tracked object poses from the frame's ``objects``."""
        for path, entry in frame.observation["objects"].items():
            if path in self.objects:
                self.objects[path].pose = entry["pose"]

    def _start(self, controls: Mapping[str, Any]) -> None:
        """Plan the commanded skills; a planning failure only sets ``failed``."""
        self.skills = []
        self.trajectory = None
        self.cursor = 0
        self.length = 0
        try:
            requests = controls["skills"] if "skills" in controls else [controls]
            if not requests:
                raise ValueError("no skills to plan")
            self.skills = [str(request["skill"]) for request in requests]
            # Each skill is planned from the state the previous one projects,
            # so relative goals chain instead of all starting from now.
            context = self.engine.initial_context(
                task=self.task, control_dt=self.context.policy_dt
            )
            positions = []
            for request in requests:
                self.planning_qpos = context.robot.qpos
                self.planning_task = context.task
                compiled = self.engine.compile([self._invocation(request)], context)
                if not bool(compiled.plan_success.all()):
                    raise RuntimeError(_failure(compiled))
                positions.append(
                    compiled.trajectory.positions[0].detach().cpu().numpy()
                )
                context = compiled.projected_context
            self.task = context.task
        except Exception as exc:
            self.state = "failed"
            self.error = f"{type(exc).__name__}: {exc}"
            return
        positions = np.concatenate(positions)
        self.trajectory = positions[:, self.order].astype(np.float32)
        self.length = len(self.trajectory)
        self.state = "running"
        self.error = None

    def _invocation(self, request: Mapping[str, Any]):
        """Build one invocation; ``_<skill>`` turns the goal into typed values."""
        skill = str(request["skill"])
        goal_value, skill_options = getattr(self, f"_{skill}")(
            dict(request.get("goal", {})), dict(request.get("options", {}))
        )
        parts = {"motion": _ARM}
        if skill in ("pick_up", "place"):
            parts["grasp"] = _EEF
        policy = MotionPolicy(
            **{**self.default_motion_policy, **request.get("motion_policy", {})}
        )
        return self.engine.make_invocation(
            skill,
            goal_value,
            control_parts={"primary": parts},
            motion_policy=policy,
            skill_options=skill_options,
        )

    def _move_end_effector(self, goal, options):
        return EndEffectorPoseGoal(self._pose_goal(goal)), MoveEndEffectorOptions(
            **options
        )

    def _move_joints(self, goal, options):
        return JointPositionGoal(self._joint_goal(goal)), MoveJointsOptions(**options)

    def _place(self, goal, options):
        if "object_pose" not in goal:
            return PlaceGoal(self._pose_goal(goal)), PlaceOptions(**options)
        # Carry the held object to ``object_pose`` with the grasp the task state
        # records for it, or the current one when no pick recorded it.
        path = str(goal["object"])
        held = [
            h.object_to_eef
            for h in self.planning_task.held_objects.values()
            if h.semantics.entity_id == path
        ]
        if held:
            object_to_eef = held[0].reshape(-1, 4, 4)[0].to(self.device)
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

    def _pick_up(
        self, goal: Mapping[str, Any], options: dict[str, Any]
    ) -> tuple[GraspGoal, PickUpOptions]:
        path = str(goal["object"])
        label = str(goal.get("label", path))
        semantics = ObjectSemantics(
            affordance=Affordance(object_label=label),
            geometry={},
            entity_id=path,
            label=label,
        )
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


def _failure(compiled: Any) -> str:
    messages = []
    for plan in compiled.skill_plans:
        diagnostics = plan.diagnostics
        if diagnostics.failure is not None:
            messages.append(f"{plan.skill_id}: {diagnostics.failure}")
        messages.extend(diagnostics.messages)
    return "; ".join(messages) or "planning failed"
