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

"""Atomic Skills as a DexSim ControlHub controller of one session robot."""

from __future__ import annotations

from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from embodichain.lab.sim.dexsim_session.skills import (
    AtomicSkillAdapter,
    SessionRigidObject,
    session_rigid_objects,
)

JOINTS = ("j0", "j1")


def _adapter(compile_result=None, compile_error=None):
    """An adapter whose engine and robot are stubs; EC order is (j1, j0)."""
    adapter = AtomicSkillAdapter(SimpleNamespace(config={"robot_cfg": "TestRobot"}))
    adapter.setup(
        SimpleNamespace(
            robot=SimpleNamespace(joint_names=JOINTS, path="arm_a"), policy_dt=0.02
        )
    )
    engine = Mock()
    engine.initial_context.side_effect = lambda task, control_dt: _context(task)
    if compile_error is not None:
        engine.compile.side_effect = compile_error
    else:
        engine.compile.return_value = compile_result
    adapter.engine = engine
    adapter.robot = Mock()
    adapter.robot.get_joint_ids.return_value = [0, 1]
    adapter.objects = {}
    adapter.order = [1, 0]
    adapter.fingers = []
    adapter.reset(None)
    return adapter, engine


def _frame(revision, controls, target=(0.0, 0.0), objects=None):
    return SimpleNamespace(
        task_state={"robot": "arm_a", "controls_revision": revision},
        controls=controls,
        robot_state=SimpleNamespace(
            target_qpos=np.asarray(target, np.float32),
            qpos=np.asarray(target, np.float32),
        ),
        observation={"objects": objects or {}},
    )


def _context(task=None, qpos=(0.0, 0.0)):
    qpos = torch.as_tensor([qpos], dtype=torch.float32)
    return SimpleNamespace(task=task, robot=SimpleNamespace(qpos=qpos))


def _compiled(samples, success=True, task="projected"):
    positions = torch.as_tensor(samples, dtype=torch.float32).unsqueeze(0)
    return SimpleNamespace(
        plan_success=torch.tensor([success]),
        trajectory=SimpleNamespace(positions=positions),
        skill_plans=(),
        projected_context=_context(task, positions[0, -1].tolist()),
    )


def _pose(x, y, z):
    pose = torch.eye(4)
    pose[:3, 3] = torch.tensor([x, y, z])
    return pose


class _Object:
    def __init__(self, pose):
        self.pose = pose

    def get_local_pose(self, to_matrix=False):
        return self.pose.unsqueeze(0)


def _grasp_adapter():
    """An adapter with a gripper, one session object and a stub robot."""
    adapter, engine = _adapter(_compiled([[0.0, 0.0]]))
    adapter.objects = {"cube": _Object(_pose(0.5, 0.0, 0.1))}
    eef = torch.eye(4)
    eef[:3, :3] = torch.tensor([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    eef[:3, 3] = torch.tensor([0.3, 0.2, 0.4])
    adapter.robot.compute_fk.return_value = eef.unsqueeze(0)
    adapter.planning_qpos = torch.zeros(1, 2)
    return adapter, engine


def test_plans_once_then_plays_samples_and_holds():
    adapter, engine = _adapter(_compiled([[1.0, 10.0], [2.0, 20.0]]))
    command = {"skill": "move_joints", "goal": {"target": [10.0, 2.0]}}
    idle = adapter.infer(_frame(0, {}, target=(0.5, 0.6)))
    assert idle.action.position.tolist() == pytest.approx([0.5, 0.6])
    assert adapter.report()["state"] == "idle"

    first = adapter.infer(_frame(1, command))
    assert adapter.report()["state"] == "running" and adapter.busy()
    # EC order (j1, j0) is mapped back to the session order (j0, j1).
    assert first.action.position.tolist() == [10.0, 1.0]
    second = adapter.infer(_frame(1, command))
    assert second.action.position.tolist() == [20.0, 2.0]
    status = adapter.report()
    assert status["state"] == "done" and status["progress"] == [2, 2]
    assert not adapter.busy()
    assert status["skills"] == ["move_joints"]
    held = adapter.infer(_frame(1, command, target=(20.0, 2.0)))
    assert held.action.position.tolist() == [20.0, 2.0]
    assert held.termination_reason is None
    assert engine.compile.call_count == 1


def test_planning_failure_and_errors_leave_the_adapter_running():
    adapter, _ = _adapter(_compiled([[0.0, 0.0]], success=False))
    out = adapter.infer(
        _frame(1, {"skill": "move_joints", "goal": {"target": [0, 0]}}, (0.3, 0.4))
    )
    assert out.action.position.tolist() == pytest.approx([0.3, 0.4])
    assert out.termination_reason is None
    status = adapter.report()
    assert status["state"] == "failed" and "planning failed" in status["error"]

    out = adapter.infer(_frame(2, {"skill": "pour", "goal": {}}))
    assert adapter.report()["state"] == "failed"
    assert "unknown skill 'pour'" in adapter.report()["error"]
    assert out.termination_reason is None


def test_a_command_sent_before_reset_runs_in_the_new_episode():
    adapter, engine = _adapter(_compiled([[1.0, 1.0]]))
    command = {"skills": [{"skill": "move_joints", "goal": {"target": [1, 1]}}]}
    adapter.infer(_frame(3, command))
    adapter.reset(None)
    adapter.infer(_frame(3, command))
    assert engine.compile.call_count == 2


_SCENE = """
def run(context, urdf, start):
    import numpy as np
    from dexsim.spawn import ArticulationDesc
    from dexsim.types import DriveType
    for name, y in (("ur5_a", 0.0), ("ur5_b", 1.0)):
        pose = np.eye(4, dtype=np.float32)
        pose[1, 3] = y
        context.builder.add_articulation(ArticulationDesc(
            name=name, urdf_path=urdf, pose=pose, fixed_base=True))
    scene = context.builder.finalize()
    for name in ("ur5_a", "ur5_b"):
        robot = scene.get_articulation(name)
        for joint in robot.get_actived_joint_names(True):
            robot.set_drive(joint_name=joint, stiffness=1e5, damping=1e3,
                            max_force=1e4, max_velocity=10.0,
                            drive_type=DriveType.FORCE, armature=0.0)
        robot.set_current_qpos(np.asarray(start, dtype=np.float32))
        robot.set_target_qpos(np.asarray(start, dtype=np.float32))
"""


def _shutdown_session(session) -> None:
    """Allow a slow World teardown only after the host accepted shutdown."""
    from dexsim.runtime.errors import ExecutionError

    try:
        session.shutdown()
    except ExecutionError as error:
        # DexSim 0.7 waits 15 seconds for its child, independently of the
        # request timeout. A closed socket alone does not prove a clean exit.
        if str(error) != "DexSim World host accepted shutdown but did not exit":
            raise
        deadline = time.monotonic() + 45
        try:
            while time.monotonic() < deadline:
                status = session.heartbeat()
                if status["state"] == "exited":
                    assert status["exit_code"] == 0, status
                    return
                time.sleep(0.25)
            raise
        finally:
            session.close()


@pytest.mark.gpu
def test_skills_drive_one_ur5_while_another_stays_manual():
    from dexsim.runtime import Session

    from embodichain.data import get_data_path

    urdf = Path(get_data_path("UniversalRobots/UR5/UR5.urdf"))
    start = [0.0, -1.2, 1.4, -1.5, -1.57, 0.0]
    control_module = "dexsim.kit.motion_policy.session_control"
    session = Session.create(backend="dexsim", headless=True, request_timeout=120)

    def control(action, **arguments):
        return session.invoke(control_module, action=action, **arguments)

    def evaluate(source):
        return np.asarray(session.evaluate(source)["result"])

    def run_skill(controls):
        control("command", robot="ur5_a", controls=controls)
        for _ in range(50):
            control("step", dt=0.005, steps=20)
            status = control("status", robot="ur5_a")["adapter_report"]
            if status["state"] != "running":
                return status
        return status

    ee = "np.asarray(scene.get_articulation('ur5_a').get_link_pose('ee_link'))[:3, 3].tolist()"
    try:
        session.run(_SCENE, arguments={"urdf": str(urdf), "start": start})
        control(
            "attach",
            robot="ur5_a",
            entrypoint="embodichain.lab.sim.dexsim_session.skills:AtomicSkillAdapter",
            config={"robot_cfg": "URRobot", "variant": "ur5"},
            physics_dt=0.005,
            sim_steps_per_control=4,
        )
        session.evaluate(
            "r = scene.get_articulation('ur5_b'); t = r.get_target_qpos().copy(); "
            "t[0] = 0.5; r.set_target_qpos(t)"
        )
        before = evaluate(ee)
        status = run_skill(
            {"skill": "move_end_effector", "goal": {"offset": [0.0, 0.1, 0.1]}}
        )
        assert status["state"] == "done", status
        assert evaluate(ee) - before == pytest.approx([0.0, 0.1, 0.1], abs=5e-3)

        target = [0.3, -1.0, 1.2, -1.7, -1.57, 0.2]
        status = run_skill({"skill": "move_joints", "goal": {"target": target}})
        assert status["state"] == "done", status
        control("step", dt=0.005, steps=40)
        qpos = evaluate(
            "np.asarray(scene.get_articulation('ur5_a').get_current_qpos()).tolist()"
        )
        assert qpos == pytest.approx(target, abs=5e-3)

        status = run_skill(
            {"skill": "move_end_effector", "goal": {"offset": [3.0, 0.0, 0.0]}}
        )
        assert status["state"] == "failed" and status["error"]
        assert control("status", robot="ur5_a")["state"] == "running"
        qpos_b = evaluate(
            "np.asarray(scene.get_articulation('ur5_b').get_current_qpos()).tolist()"
        )
        assert qpos_b[0] == pytest.approx(0.5, abs=5e-3)
        assert control("detach", robot="ur5_a")["state"] == "detached"
    finally:
        _shutdown_session(session)


def test_pick_up_grasps_the_object_centre_with_the_current_orientation():
    adapter, engine = _grasp_adapter()
    adapter._invocation(
        {
            "skill": "pick_up",
            "goal": {"object": "cube", "offset": [0.0, 0.0, 0.01]},
            "options": {"lift_height": 0.2},
        }
    )
    skill, goal = engine.make_invocation.call_args.args
    kwargs = engine.make_invocation.call_args.kwargs
    assert skill == "pick_up"
    assert kwargs["control_parts"] == {"primary": {"motion": "arm", "grasp": "eef"}}
    assert goal.semantics.entity_id == "cube" and goal.grasp_xpos is None
    options = kwargs["skill_options"]
    assert options.lift_height == 0.2
    grasp = _pose(0.5, 0.0, 0.1) @ options.fixed_object_to_eef
    # Object centre plus the world offset, gripper orientation unchanged.
    assert grasp[:3, 3].tolist() == pytest.approx([0.5, 0.0, 0.11])
    for row, expected in zip(
        grasp[:3, :3].tolist(), [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    ):
        assert row == pytest.approx(expected)


def test_pick_up_accepts_explicit_grasps():
    adapter, engine = _grasp_adapter()
    pose = _pose(0.5, 0.0, 0.12).tolist()
    adapter._invocation(
        {"skill": "pick_up", "goal": {"object": "cube", "grasp_pose": pose}}
    )
    goal = engine.make_invocation.call_args.args[1]
    assert goal.grasp_xpos[0].tolist() == pose
    offset = _pose(0.0, 0.0, 0.03).tolist()
    adapter._invocation(
        {"skill": "pick_up", "goal": {"object": "cube", "grasp_offset": offset}}
    )
    options = engine.make_invocation.call_args.kwargs["skill_options"]
    assert options.fixed_object_to_eef.tolist() == offset


def test_place_uses_the_gripper_binding_and_carries_the_held_object():
    adapter, engine = _grasp_adapter()
    adapter._invocation({"skill": "place", "goal": {"offset": [0.0, 0.25, -0.1]}})
    skill, goal = engine.make_invocation.call_args.args
    assert skill == "place"
    assert goal.xpos[0, :3, 3].tolist() == pytest.approx([0.3, 0.45, 0.3])
    assert engine.make_invocation.call_args.kwargs["control_parts"] == {
        "primary": {"motion": "arm", "grasp": "eef"}
    }
    # The symbolic task state projected by one plan seeds the next plan.
    command = {"skill": "move_joints", "goal": {"target": [0.0, 0.0]}}
    adapter.infer(_frame(1, command))
    adapter.infer(_frame(2, command))
    contexts = engine.initial_context.call_args_list
    assert contexts[0].kwargs["task"] is None
    assert contexts[1].kwargs["task"] == "projected"
    adapter.reset(None)
    assert adapter.task is None


_PICK_SCENE = """
def run(context, urdf, cube_xy):
    import numpy as np, torch
    from dexsim import spawn
    from dexsim.types import DriveType
    from examples.sim.atomic_skill.support import (
        create_ur5_gripper_robot_cfg, get_hand_open_close_qpos, make_eef_pose_at)
    from embodichain.lab.sim.dexsim_session.skills import bind_session_robot

    b = context.builder
    b.add_articulation(spawn.ArticulationDesc(name="ur5", urdf_path=urdf, fixed_base=True))
    ground = spawn.GeometryDesc.cube((4.0, 4.0, 0.1))
    pose = np.eye(4, dtype=np.float32); pose[2, 3] = -0.05
    b.add_object(spawn.ObjectDesc(name="ground", pose=pose,
        renders=[spawn.RenderDesc.from_geometry(ground)],
        collisions=[spawn.CollisionDesc.from_geometry(ground)],
        physics=spawn.RigidBodyPhysicsDesc.static()))
    cube = spawn.GeometryDesc.cube((0.05, 0.05, 0.05))
    pose = np.eye(4, dtype=np.float32); pose[:3, 3] = (*cube_xy, 0.025)
    b.add_object(spawn.ObjectDesc(name="cube", pose=pose,
        renders=[spawn.RenderDesc.from_geometry(cube)],
        collisions=[spawn.CollisionDesc.from_geometry(cube)],
        physics=spawn.RigidBodyPhysicsDesc.dynamic(mass=0.05)))
    scene = b.finalize()
    handle = scene.get_articulation("ur5")
    for joint in handle.get_actived_joint_names(True):
        arm = joint.startswith("joint")
        handle.set_drive(joint_name=joint, stiffness=5e4 if arm else 1e3,
                         damping=5e3 if arm else 1e2, max_force=1e6 if arm else 1e4,
                         max_velocity=10.0, drive_type=DriveType.FORCE, armature=0.0)
    robot = bind_session_robot(scene, "ur5", create_ur5_gripper_robot_cfg())
    hand_open, hand_close = get_hand_open_close_qpos(robot)
    ok, arm_q = robot.compute_ik(
        pose=make_eef_pose_at(robot, torch.tensor([[*cube_xy, 0.36]])),
        joint_seed=robot.get_qpos(name="arm"), name="arm")
    assert bool(ok.all())
    q = np.asarray(handle.get_current_qpos(), np.float32).copy()
    names = list(handle.get_actived_joint_names(True))
    for part, values in (("arm", arm_q[0]), ("eef", hand_open)):
        for name, value in zip(robot.control_parts[part], values.tolist()):
            q[names.index(name)] = value
    handle.set_current_qpos(q)
    handle.set_target_qpos(q)
    return {"open": hand_open.tolist(), "grasp": hand_close.tolist()}
"""


@pytest.mark.gpu
def test_pick_up_and_place_a_session_cube(monkeypatch):
    """Tutorial UR5 + PGI picks a session cube by path and places it elsewhere."""
    from dexsim.runtime import Session

    from embodichain.lab.sim.dexsim_session.skills import (
        assemble_robot_urdf,
        resolve_session_robot_cfg,
    )

    repository = str(Path(__file__).resolve().parents[2])
    monkeypatch.syspath_prepend(repository)
    factory = "examples.sim.atomic_skill.support:create_ur5_gripper_robot_cfg"
    urdf = assemble_robot_urdf(resolve_session_robot_cfg(factory=factory))
    control_module = "dexsim.kit.motion_policy.session_control"
    cube = "np.asarray(scene.get_object('cube').get_local_pose())[:3, 3].tolist()"
    session = Session.create(backend="dexsim", headless=True, request_timeout=300)

    def control(action, **arguments):
        return session.invoke(control_module, action=action, **arguments)

    def run_skill(controls):
        control("command", robot="ur5", controls=controls)
        for _ in range(80):
            control("step", dt=0.005, steps=20)
            status = control("status", robot="ur5")["adapter_report"]
            if status["state"] != "running":
                return status
        return status

    try:
        session.evaluate(f"import sys; sys.path.insert(0, {repository!r})")
        gripper = session.run(
            _PICK_SCENE, arguments={"urdf": urdf, "cube_xy": [-0.42, -0.08]}
        )["result"]
        control("step", dt=0.005, steps=40)
        start = np.asarray(session.evaluate(cube)["result"])
        control(
            "attach",
            robot="ur5",
            entrypoint="embodichain.lab.sim.dexsim_session.skills:AtomicSkillAdapter",
            config={
                "robot_cfg_factory": factory,
                "gripper": gripper,
                "motion_policy": {"strategy": "motion_gen", "sample_count": 120},
            },
            physics_dt=0.005,
            sim_steps_per_control=4,
        )
        status = run_skill(
            {
                "skill": "pick_up",
                # Top-down: the pre-grasp backs off along the grasp's +Z.
                "goal": {
                    "object": "cube",
                    "grasp_offset": [
                        [1, 0, 0, 0],
                        [0, -1, 0, 0],
                        [0, 0, -1, 0],
                        [0, 0, 0, 1],
                    ],
                },
                "options": {"lift_height": 0.16, "hand_interp_steps": 12},
            }
        )
        assert status["state"] == "done", status
        lifted = np.asarray(session.evaluate(cube)["result"])
        assert lifted[2] - start[2] > 0.1  # carried, not left on the ground
        status = run_skill(
            {
                "skill": "place",
                "goal": {"offset": [0.0, 0.25, -0.16]},
                "options": {"lift_height": 0.10, "hand_interp_steps": 12},
            }
        )
        assert status["state"] == "done", status
        control("step", dt=0.005, steps=100)
        placed = np.asarray(session.evaluate(cube)["result"])
    finally:
        _shutdown_session(session)
    assert placed[1] - start[1] == pytest.approx(0.25, abs=0.05)
    assert placed[2] == pytest.approx(start[2], abs=0.01)  # back on the ground


def test_place_carries_the_object_to_its_pose_with_the_held_grasp():
    adapter, engine = _grasp_adapter()
    held = SimpleNamespace(
        semantics=SimpleNamespace(entity_id="cube"),
        object_to_eef=_pose(0.0, 0.0, 0.15).unsqueeze(0),
    )
    adapter.planning_task = SimpleNamespace(held_objects={"eef": held})
    target = _pose(0.2, 0.3, 0.05).tolist()
    adapter._invocation(
        {"skill": "place", "goal": {"object": "cube", "object_pose": target}}
    )
    goal = engine.make_invocation.call_args.args[1]
    assert goal.xpos[0, 0, :3, 3].tolist() == pytest.approx([0.2, 0.3, 0.2])
    # Not held: the measured object-to-end-effector transform is used.
    adapter.planning_task = SimpleNamespace(held_objects={})
    adapter._invocation(
        {"skill": "place", "goal": {"object": "cube", "object_pose": target}}
    )
    goal = engine.make_invocation.call_args.args[1]
    # The stub end effector sits at (0.3, 0.2, 0.4), the cube at (0.5, 0.0, 0.1).
    assert goal.xpos[0, 0, :3, 3].tolist() == pytest.approx([0.0, 0.5, 0.35], abs=1e-6)


def test_relative_goals_in_a_sequence_start_where_the_previous_skill_ends():
    adapter, engine = _adapter()
    engine.compile.side_effect = [_compiled([[1.0, 1.0]]), _compiled([[2.0, 2.0]])]
    # FK of the planning state: its first joint becomes the x position.
    adapter.robot.compute_fk.side_effect = lambda qpos, **_: _pose(
        float(qpos[0, 0]), 0.0, 0.0
    ).unsqueeze(0)
    step = {"skill": "move_end_effector", "goal": {"offset": [0.1, 0.0, 0.0]}}
    adapter.infer(_frame(1, {"skills": [step, step]}))
    goals = [call.args[1] for call in engine.make_invocation.call_args_list]
    assert [float(goal.xpos[0, 0, 3]) for goal in goals] == pytest.approx([0.1, 1.1])
    first, second = (call.args[1] for call in engine.compile.call_args_list)
    assert second.robot.qpos.tolist() == [[1.0, 1.0]]
    assert adapter.trajectory.tolist() == [[1.0, 1.0], [2.0, 2.0]]


@pytest.mark.parametrize(
    "controls, error",
    [({"skills": []}, "no skills"), ({"skills": [{}]}, "KeyError")],
)
def test_malformed_commands_fail_the_command_not_the_adapter(controls, error):
    adapter, engine = _adapter(_compiled([[0.0, 0.0]]))
    out = adapter.infer(_frame(1, controls, target=(0.3, 0.4)))
    assert out.action.position.tolist() == pytest.approx([0.3, 0.4])
    report = adapter.report()
    assert report["state"] == "failed" and error in report["error"]
    assert not adapter.busy() and engine.compile.call_count == 0


def test_object_poses_refresh_from_the_frame_observation():
    adapter, _ = _grasp_adapter()
    moved = _pose(0.6, 0.1, 0.1).numpy()
    adapter.objects = {
        "cube": SessionRigidObject("cube", np.eye(4), torch.device("cpu"))
    }
    adapter.infer(_frame(0, {}, objects={"cube": {"pose": moved}, "other": {}}))
    assert adapter.objects["cube"].get_local_pose()[0].tolist() == moved.tolist()


def test_session_objects_include_single_link_articulations():
    from dexsim.scene import SpawnedArticulation, SpawnedRigidBody

    def handle(spec, path, **values):
        item = Mock(spec=spec)
        item.path = path
        item.get_world_pose.return_value = _pose(*values.pop("xyz")).numpy()
        for name, value in values.items():
            getattr(item, name).return_value = value
        return item

    cube = handle(SpawnedRigidBody, "/cube", xyz=(1, 0, 0), has_physical_shape=True)
    cube.get_actor_type.return_value.name = "DYNAMIC"
    table = handle(SpawnedRigidBody, "/table", xyz=(0, 0, 0), has_physical_shape=True)
    table.get_actor_type.return_value.name = "STATIC"
    mug = handle(SpawnedArticulation, "/mug", xyz=(0, 1, 0), get_dof=0)
    arm = handle(SpawnedArticulation, "/arm", xyz=(0, 0, 0), get_dof=6)
    scene = SimpleNamespace(handles={h.path: h for h in (cube, table, mug, arm)})
    objects = session_rigid_objects(scene)
    assert set(objects) == {"/cube", "/mug"}
    assert objects["/mug"].get_local_pose()[0, :3, 3].tolist() == [0.0, 1.0, 0.0]


def test_a_scene_robot_needs_no_registry_configuration():
    adapter = AtomicSkillAdapter(
        SimpleNamespace(
            config={
                "arm_joints": ["j0", "j1"],
                "end_link": "tool",
                "gripper": {"joints": ["f0"], "open": [0.04], "grasp": [0.0]},
            }
        )
    )
    adapter.setup(
        SimpleNamespace(
            robot=SimpleNamespace(
                joint_names=JOINTS, path="/World/fr3", root_name="base"
            ),
            policy_dt=0.02,
        )
    )
    cfg = adapter._scene_robot_cfg("/World/fr3")
    assert cfg.uid == "fr3"
    assert cfg.control_parts == {"arm": ["j0", "j1"], "eef": ["f0"]}
    assert cfg.solver_cfg["arm"].end_link_name == "tool"
    assert cfg.solver_cfg["arm"].root_link_name == "base"
    missing = AtomicSkillAdapter(SimpleNamespace(config={}))
    with pytest.raises(ValueError, match="arm_joints and end_link"):
        missing._scene_robot_cfg("/World/fr3")


def _done(adapter, skill, start, now, qpos, final=(0.0, 0.0)):
    """``adapter`` after one ``skill`` on "cube" moved it from ``start`` to ``now``."""
    adapter.goals = [(skill, {"object": "cube"})]
    adapter.start_poses = {"cube": start.numpy()}
    adapter.objects = {
        "cube": SessionRigidObject("cube", now.numpy(), torch.device("cpu"))
    }
    adapter.qpos = np.asarray(qpos, float)
    adapter.final = np.asarray(final, float)
    return adapter._outcome()


def test_the_outcome_reports_errors_and_judges_only_the_grasp():
    adapter, _ = _adapter()
    adapter.gripper, adapter.fingers = {"joints": ["j1"], "grasp": [0.0]}, [1]
    lifted, resting = _pose(0.5, 0.0, 0.15), _pose(0.5, 0.0, 0.1)
    held = _done(adapter, "pick_up", resting, lifted, qpos=(0.2, 0.01))
    # The fingers stop on the object; only the arm joint counts as error.
    assert held["joint_error"] == pytest.approx(0.2)
    assert held["objects"]["cube"]["risen"] == pytest.approx(0.05)
    assert held["grasped"] and held["gripper_short_of_closed"] == pytest.approx(0.01)
    assert not _done(adapter, "pick_up", resting, resting, qpos=(0.0, 0.0))["grasped"]
    # Closed fingers mean nothing is between them, even when the object rose.
    assert not _done(adapter, "pick_up", resting, lifted, qpos=(0.0, 0.0))["grasped"]
    placed = _done(adapter, "place", lifted, resting, qpos=(0.0, 0.0))
    assert "grasped" not in placed and "ok" not in placed

    adapter.gripper, adapter.fingers = None, []
    assert _done(adapter, "pick_up", resting, lifted, qpos=(0.0, 0.0))["grasped"]


def test_a_dry_run_plans_without_touching_the_motion():
    adapter, engine = _adapter(_compiled([[1.0, 10.0], [2.0, 20.0]]))
    adapter.scene = SimpleNamespace(handles={})
    command = {"skill": "move_joints", "goal": {"target": [10.0, 2.0]}}
    adapter.infer(_frame(1, command))
    before = (
        adapter.trajectory.copy(),
        adapter.cursor,
        adapter.revision,
        adapter.state,
    )

    assert adapter.plan([command]) == {"planned": True, "error": None}
    engine.compile.return_value = _compiled([[0.0, 0.0]], success=False)
    result = adapter.plan([command, command])
    assert not result["planned"] and "step 1 (move_joints)" in result["error"]
    after = (adapter.trajectory, adapter.cursor, adapter.revision, adapter.state)
    assert after[0].tolist() == before[0].tolist() and after[1:] == before[1:]
