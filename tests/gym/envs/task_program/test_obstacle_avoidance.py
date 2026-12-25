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

"""Configured free-space planning across simultaneous UR arms and selected rows."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest
import torch
import yaml

from embodichain.lab.gym.envs.demo import execute_demo_episode
from embodichain.lab.gym.utils.gym_utils import config_to_cfg, load_trajectory
from embodichain.lab.gym.utils.registration import discover_task_packages, make
from embodichain.lab.sim.atomic_skills import (
    TaskState,
    HeldObjectState,
    Affordance,
    ObjectSemantics,
    EndpointCommand,
    JointPositionPayload,
    JointPositionTarget,
    RuntimeCommandFrame,
)
from embodichain.lab.sim.motion.motion_generator import MotionGenOptions
from embodichain.lab.sim.motion.planners.utils import PlanState
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError
from embodichain.utils.utility import load_config

pytestmark = [pytest.mark.slow, pytest.mark.requires_sim]
_EXAMPLE = (
    Path(__file__).resolve().parents[4]
    / "examples/sim/task_program/multi_arm_avoidance"
)


def _face_arms(folder: Path) -> None:
    """Keep the two local motions but make both tools cross the same volume."""
    shutil.copytree(_EXAMPLE, folder)
    path = folder / "embodiment.yaml"
    embodiment = yaml.safe_load(path.read_text())
    urdf = embodiment["simulation"]["urdf_cfg"]
    urdf["fname"] = "avoidance_crossing_1200"
    path = folder / "task_program/integration.yaml"
    integration = yaml.safe_load(path.read_text())
    routes = integration["runtime_services"]["registered_semantic_lowerers"][0][
        "routes"
    ]
    for sign, component, route in zip(
        (1.0, -1.0), urdf["components"], routes, strict=True
    ):
        root = torch.diag(torch.tensor([sign, sign, 1.0, 1.0], dtype=torch.float64))
        root[0, 3] = sign * 0.60
        root[2, 3] = 0.5
        original = torch.tensor(component["transform"], dtype=root.dtype)
        pose = torch.tensor(route["poses"][0], dtype=root.dtype).reshape(4, 4)
        component["transform"] = root.tolist()
        route["poses"] = [
            (root @ torch.linalg.solve(original, pose)).flatten().tolist()
        ]
    path.write_text(yaml.safe_dump(integration, sort_keys=False))
    (folder / "embodiment.yaml").write_text(yaml.safe_dump(embodiment, sort_keys=False))
    path = folder / "env.yaml"
    scene = yaml.safe_load(path.read_text())
    scene["simulation"] = {"rigid_object": []}
    path.write_text(yaml.safe_dump(scene))


@pytest.mark.parametrize("crossing", [False, True], ids=["posts", "crossing"])
def test_parallel_transit(
    crossing: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spatial detours and time offsets must both survive native execution."""
    discover_task_packages()
    folder = _EXAMPLE
    if crossing:
        folder = tmp_path / "facing"
        _face_arms(folder)
    source = folder / "task.yaml"
    payload = load_config(source)
    payload.pop("renderer", None)
    if crossing:
        payload["id"] = "MultiArmAvoidance-Crossing-v0"
    cfg = config_to_cfg(payload, source_path=source)
    cfg.init_rollout_buffer = False
    cfg.record_trajectory = True
    cfg.trajectory_auto_save = False
    env = make(payload["id"], cfg=cfg)
    try:
        env.reset(seed=42, options={"save_data": False})
        robot = env.robot
        if not crossing:
            with monkeypatch.context() as patch:
                patch.setattr(robot.cfg, "body_scale", (2.0, 2.0, 2.0))
                with pytest.raises(ValueError, match="unit robot scale"):
                    env.task_program_adapter.for_env_ids((1, 0)).assemble_runtime(
                        env.cfg.task_program.integration
                    )
        assembly = env.task_program_adapter.for_env_ids((1, 0)).assemble_runtime(
            env.cfg.task_program.integration
        )
        rows = torch.tensor([1, 0])
        assembly.observation_provider.observe(TaskState(batch_size=2, device="cpu"))
        parts = ("left_arm", "right_arm")
        ids = [robot.get_joint_ids(part) for part in parts]
        start = robot.get_qpos()[rows].clone()
        goal = start.clone()
        for group in ids:
            goal[:, group[0]] = 0.65

        # A single straight simultaneous transition is physically blocked in
        # both layouts. Reject it before buffering any command.
        frame = RuntimeCommandFrame(
            commands=tuple(
                EndpointCommand(
                    target=JointPositionTarget(part, tuple(group)),
                    payload=JointPositionPayload(positions=goal[:, group]),
                )
                for part, group in zip(parts, ids, strict=True)
            ),
            active_mask=torch.ones(2, dtype=torch.bool),
            env_ids=rows,
            hold_duration=torch.full((2,), env.step_dt),
        )
        with pytest.raises(ParallelSafetyError, match="environment 1"):
            assembly.command_sink.send(frame, timeout=1.0)
        assert not assembly.command_sink.pending_count

        if not crossing:
            # Only the rejected row should brake when its old drive target is
            # blocked. An eligible command to that target still fails above.
            stopped = assembly.observation_provider.parked_hold(rows[:1], goal[:1])
            torch.testing.assert_close(stopped, start[:1])
            # Reuse one live planner with a blocked goal in physical row 1
            # and an unobstructed direct path in row 0.
            post = env.sim.get_rigid_object("west_post")
            initial = post.get_local_pose().clone()
            moved = initial.clone()
            moved[1, :3] = torch.tensor([-0.4253, -1.3105, 0.781])
            moved[0, 0] = 2.0
            post.set_local_pose(moved)
            planner = assembly.engine.motion_generator
            options = MotionGenOptions(
                strategy="ik_interp",
                control_part=parts[0],
                start_qpos=start[:, ids[0]],
                sample_count=50,
                interpolation_dt=env.step_dt,
                acceleration_limit=3.0,
            )
            plan = planner.generate([PlanState(qpos=goal[:, ids[0]])], options)
            assert plan.success.tolist() == [False, True]
            torch.testing.assert_close(
                plan.positions[0], start[0, ids[0]].expand_as(plan.positions[0])
            )
            torch.testing.assert_close(plan.positions[1, -1], goal[1, ids[0]])
            torch.testing.assert_close(
                plan.positions[1, :, 1:],
                start[1, ids[0][1:]].expand_as(plan.positions[1, :, 1:]),
            )
            post.set_local_pose(initial)

        result = execute_demo_episode(env)
        assert result.completed and result.all_success
        path = tmp_path / "transit.pt"
        env.save_trajectory(str(path))
        commands = load_trajectory(path)["actions"]
        torch.testing.assert_close(commands[:, -1], goal.flip(0), atol=0.001, rtol=0)
        if crossing:
            left, right = [(commands[:, :, group[0]] + 0.65).abs() for group in ids]
            assert (((left > 0.01) & (right < 1e-5)).any(dim=1)).all()
        else:
            for group in ids:
                delta = commands[:, :, group[1:]] - commands[:, :1, group[1:]]
                assert (delta.abs().amax((1, 2)) > 0.1).all()
        for name in ("left", "right"):
            target = robot.compute_fk(
                robot.get_qpos(name + "_arm", target=True),
                name=name + "_arm",
                to_matrix=True,
            )
            actual = robot.get_link_pose(name + "_ee_link", to_matrix=True)
            assert (target[:, :3, 3] - actual[:, :3, 3]).norm(dim=1).max() < 0.015
        if not crossing:
            # The planned final hold is valid. A post-plan limit update on
            # one physical world must also affect the existing gate in
            # reversed row order. Native setters can change the angle chart,
            # so exercise them after checking the recorded trajectory.
            gate = assembly.parallel_safety_validator
            hold = commands[rows, -1]
            gate.check(rows, hold)
            joint = ids[0][0]
            original = robot.body_data.qpos_limits[0, joint].clone().reshape(1, 2)
            reduced = original.clone()
            reduced[0, 1] = 0.5
            try:
                robot.set_qpos_limits(reduced, joint_ids=[joint], env_ids=[0])
                with pytest.raises(ParallelSafetyError, match="environment 0"):
                    gate.check(rows, hold)
            finally:
                robot.set_qpos_limits(original, joint_ids=[joint], env_ids=[0])
    finally:
        env.close()


def test_loaded_transit_prediction_and_live_recovery(tmp_path: Path) -> None:
    """Only the load reaches the high beam. A moving post needs a timed wait."""
    discover_task_packages()
    folder = tmp_path / "loaded"
    shutil.copytree(_EXAMPLE, folder)
    path = folder / "env.yaml"
    scene = yaml.safe_load(path.read_text())
    scene["simulation"]["background"].append(
        {
            "uid": "parcel",
            "body_type": "kinematic",
            "init_pos": [-0.558, -0.563, 1.16],
            "shape": {"shape_type": "Cube", "size": [0.1, 0.1, 0.1]},
        }
    )
    path.write_text(yaml.safe_dump(scene))
    path = folder / "task_program/integration.yaml"
    integration = yaml.safe_load(path.read_text())
    integration["runtime_services"]["obstacle_avoidance"].update(
        prediction_horizon_s=2.0,
        payloads=[
            dict(resource="west", object="parcel", robot="DualUR5", link="left_ee_link")
        ],
    )
    path.write_text(yaml.safe_dump(integration))
    source = folder / "task.yaml"
    payload = load_config(source)
    payload["id"] = "MultiArmAvoidance-Loaded-v0"
    payload.pop("renderer", None)
    cfg = config_to_cfg(payload, source_path=source)
    cfg.init_rollout_buffer = False
    env = make(payload["id"], cfg=cfg)
    try:
        env.reset(seed=42, options={"save_data": False})
        assembly = env.task_program_adapter.for_env_ids((1, 0)).assemble_runtime(
            env.cfg.task_program.integration
        )
        planner = assembly.engine.motion_generator
        rows = torch.tensor([1, 0])
        post = env.sim.get_rigid_object("west_post")
        initial = post.get_local_pose().clone()
        moved = initial.clone()
        moved[:, :3] = torch.tensor([-0.62, -0.96, 1.335])
        post.set_local_pose(moved)
        ids = env.robot.get_joint_ids("left_arm")
        start = env.robot.get_qpos()[rows][:, ids]
        goal = start.clone()
        goal[:, 0] = 0.65
        options = MotionGenOptions(
            strategy="ik_interp",
            control_part="left_arm",
            start_qpos=start,
            sample_count=50,
            interpolation_dt=env.step_dt,
            acceleration_limit=3.0,
        )
        empty = TaskState(batch_size=2, device="cpu")
        loaded = TaskState(
            batch_size=2,
            device="cpu",
            held_objects={
                "west": HeldObjectState(
                    semantics=ObjectSemantics(
                        affordance=Affordance(), geometry={}, entity_id="parcel"
                    ),
                    object_to_eef=torch.eye(4),
                    grasp_xpos=torch.eye(4),
                    env_mask=torch.tensor([True, False]),
                )
            },
        )
        planner.world.observe_holds(loaded, rows)
        loaded_path = planner.generate([PlanState(qpos=goal)], options)
        assert loaded_path.success.all()
        changes = (
            (loaded_path.positions[:, :, 1:] - start[:, None, 1:]).abs().amax((1, 2))
        )
        assert changes[0] > 0.05 and changes[1] < 1e-5
        planner.world.observe_holds(empty, rows)
        direct = planner.generate([PlanState(qpos=goal)], options)
        assert direct.success.all()
        torch.testing.assert_close(
            direct.positions[:, :, 1:],
            start[:, None, 1:].expand_as(direct.positions[:, :, 1:]),
        )
        # Sample the same scripted speed twice in arena 1. The object is
        # clear now but will cross the direct path near its midpoint.
        moved[:, :3] = torch.tensor([-0.32, -0.96, 0.60])
        dt = env.sim.sim_config.physics_dt
        for step in range(3):
            if step:
                env.sim.update(step=1)
            moved[1, 0] = -0.32 - (step - 2) * dt * 0.32
            post.set_local_pose(moved)
            planner.world.snapshot(rows)
        timed = planner.generate([PlanState(qpos=goal)], options)
        assert timed.success.all()
        assert timed.positions.shape[1] > direct.positions.shape[1]
        delay = timed.positions.shape[1] - direct.positions.shape[1]
        torch.testing.assert_close(timed.positions[0, delay:], direct.positions[0])
        torch.testing.assert_close(timed.positions[1, :-delay], direct.positions[1])

        # Start without a west obstacle in row 1. Restore it only after
        # dispatch and require a new attempt from the live observation.
        env.reset(seed=42, options={"save_data": False})
        moved = initial.clone()
        moved[1, 0] = 2.0
        post.set_local_pose(moved)
        steps = 0

        def restore(*args: object) -> None:
            nonlocal steps
            steps += 1
            if steps == 9:
                post.set_local_pose(initial)

        result = execute_demo_episode(env, step_observer=restore)
        assert result.completed and result.all_success
        branches = result.to_metadata()["segments"][0]["metadata"]["runtime"][
            "branches"
        ]
        attempts = branches["branch_0"]["calls"][0]["plan_attempts"]
        assert [a["recovery_counters"]["replans"] for a in attempts] == [[0, 0], [0, 1]]
        assert len(branches["branch_1"]["calls"][0]["plan_attempts"]) == 1
    finally:
        env.close()


@pytest.mark.parametrize("deployment", ["cooperative_transport", "group_transport"])
def test_cooperative_transport_replans_with_closed_grippers(deployment: str) -> None:
    """A new post blocks a beam between the grasp points after pickup."""
    discover_task_packages()
    source = _EXAMPLE.parent / deployment / "task.yaml"
    payload = load_config(source)
    payload.pop("renderer", None)
    cfg = config_to_cfg(payload, source_path=source)
    cfg.init_rollout_buffer = False
    env = make(payload["id"], cfg=cfg)
    try:
        env.reset(seed=42, options={"save_data": False})
        post = env.sim.get_rigid_object("post")
        beam = env.sim.get_rigid_object("beam")
        obstacle = post.get_local_pose().clone()
        parked = obstacle.clone()
        parked[1, 0] = 1.5
        post.set_local_pose(parked)
        samples = []
        readings = []

        def obstruct(*args: object) -> None:
            samples.append(beam.get_local_pose()[:, :3].clone())
            if deployment == "group_transport" and len(samples) in (
                110,
                145,
                166,
                181,
                225,
            ):
                # Independently verify all six physical pads from native contacts.
                sensor = env.sim.get_sensor("team_grip_beam")
                sensor.update()
                data = sensor.get_data()
                a, b = data["user_ids"].unbind(-1)
                body = sensor.get_actor_ids("beam")
                pad = torch.where(a == body, b, torch.where(b == body, a, -1))
                ids = sensor.get_actor_ids(
                    "Trio",
                    [
                        f"{arm}_fr3_{finger}finger"
                        for arm in ("right", "center", "left")
                        for finger in ("left", "right")
                    ],
                )
                impulse = torch.where(
                    data["is_valid"] & data["impulse_valid"], data["impulse"].abs(), 0.0
                )
                dt = sensor.get_impulse_duration(env.sim.sim_config.physics_dt)
                readings.append(
                    ((ids[:, :, None] == pad[:, None, :]) * impulse[:, None, :]).sum(-1)
                    / dt
                )
            if len(samples) == 146:
                post.set_local_pose(obstacle)

        result = execute_demo_episode(env, step_observer=obstruct)
        assert result.completed and result.all_success
        call = result.to_metadata()["segments"][0]["metadata"]["runtime"]["calls"][0]
        attempts = call["plan_attempts"]
        assert [a["recovery_counters"]["replans"] for a in attempts] == [[0, 0], [0, 1]]
        assert [s["name"] for s in attempts[1]["trajectory_segments"]] == [
            "move",
            "hold",
            "release",
            "retreat",
        ]
        if deployment == "group_transport":
            targets = attempts[0]["planner_diagnostics"]["metadata"]["load_sharing"]
            assert targets["feasible"] == [True, True]
            forces = torch.stack(readings)
            assert forces.shape == (5, 2, 6)
            assert forces[:-1].amin() > 3.0 and forces[:-1].amax() < 10.0
            measured = forces[:-1].reshape(4, 2, 3, 2).mean(dim=(0, 3))
            torch.testing.assert_close(
                measured, torch.tensor(targets["normal_target_n"]), rtol=0.0, atol=0.45
            )
            assert torch.count_nonzero(forces[-1]) == 0
        xyz = torch.stack(samples)
        assert (xyz[145, :, 2] > 0.09).all()
        for trajectory in xyz.unbind(dim=1):
            # Both physical beams must clear the post with their lower face.
            crossing = trajectory[(trajectory[:, 0] - 0.48).abs() < 0.03]
            assert len(crossing) and crossing[:, 2].amin() > 0.145
            torch.testing.assert_close(
                trajectory[-1],
                trajectory.new_tensor([0.58, 0.0, 0.026]),
                atol=0.006,
                rtol=0,
            )
    finally:
        env.close()


def test_group_wrenches_turn_during_recovery() -> None:
    """Lift against gravity using measured shear and turn once across recovery."""
    pytest.importorskip("mujoco")
    pytest.importorskip("newton")
    discover_task_packages()
    source = _EXAMPLE.parent / "group_transport" / "task.wrench.yaml"
    payload = load_config(source)
    payload.pop("renderer", None)
    cfg = config_to_cfg(payload, source_path=source)
    cfg.init_rollout_buffer = False
    env = make(payload["id"], cfg=cfg)
    try:
        env.reset(seed=42, options={"save_data": False})
        beam = env.sim.get_rigid_object("beam")
        post = env.sim.get_rigid_object("post")
        obstacle = post.get_local_pose().clone()
        parked = obstacle.clone()
        parked[:, 0] = 1.5
        post.set_local_pose(parked)
        samples = []

        def observe(*args: object) -> None:
            samples.append(beam.get_local_pose(True)[0].clone())
            if len(samples) == 144:
                sensor = env.sim.get_sensor("team_grip_beam")
                sensor.update()
                rows = sensor.get_data()
                valid = rows["is_valid"][0]
                assert valid.any() and rows["friction_valid"][0, valid].all()
                on_body = (
                    rows["user_ids"][0, valid, 0] == sensor.get_actor_ids("beam")[0, 0]
                )
                vertical = rows["friction"][0, valid, 2]
                dt = sensor.get_impulse_duration(env.sim.sim_config.physics_dt)
                support = torch.where(on_body, vertical, -vertical).sum() / dt
                assert support.item() == pytest.approx(0.36 * 9.81, abs=0.25)
            if len(samples) == 146:
                post.set_local_pose(obstacle)

        result = execute_demo_episode(env, step_observer=observe)
        assert result.completed and result.all_success
        attempts = result.to_metadata()["segments"][0]["metadata"]["runtime"]["calls"][
            0
        ]["plan_attempts"]
        assert attempts[-1]["recovery_counters"]["replans"] == [1]
        for attempt in attempts:
            diag = attempt["planner_diagnostics"]["metadata"]["load_sharing"]
            assert diag["measurement"] == "normal_and_friction"
            assert diag["wrench"]["peak_required_moment_nm"][0] > 1e-3
        poses = torch.stack(samples)
        crossing = poses[(poses[:, 0, 3] - 0.48).abs() < 0.03]
        assert len(crossing) and crossing[:, 2, 3].amin() > 0.145
        assert poses[-1, 0, 3].item() == pytest.approx(0.58, abs=0.004)
        assert poses[-1, 2, 3].item() == pytest.approx(0.026, abs=0.001)
        yaw = torch.atan2(poses[-1, 1, 0], poses[-1, 0, 0]).rad2deg()
        assert yaw.item() == pytest.approx(3.0, abs=0.2)
        sensor = env.sim.get_sensor("team_grip_beam")
        sensor.update()
        assert not sensor.get_data()["is_valid"].any()
    finally:
        env.close()
