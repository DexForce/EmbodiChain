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

"""Physical planning, collision checks and replay across independently mounted arms."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from embodichain.lab.gym.envs.demo import execute_demo_episode
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
from embodichain.lab.gym.envs.wrapper.replay import ReplayWrapper
from embodichain.lab.gym.utils.gym_utils import config_to_cfg, load_trajectory
from embodichain.lab.gym.utils.registration import discover_task_packages, make
from embodichain.lab.sim.atomic_skills import (
    EndpointCommand,
    JointPositionPayload,
    JointPositionTarget,
    RuntimeCommandFrame,
)
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError
from embodichain.utils.utility import load_config

pytestmark = [pytest.mark.slow, pytest.mark.requires_sim]


@pytest.fixture(scope="module")
def calibrated_env(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[EmbodiedEnv]:
    """Use the registered deployment with two different joint calibration samples."""
    discover_task_packages()
    source = (
        Path(__file__).resolve().parents[4]
        / "examples/sim/task_program"
        / getattr(request, "param", "calibrated_arms")
        / "task.yaml"
    )
    payload = load_config(source)
    if source.parent.name == "calibrated_pick":
        evaluation = tmp_path_factory.mktemp("calibrated_eval") / "evaluation.yaml"
        evaluation.write_text("""graph:
  roots: [released]
  rules:
    released:
      kind: command_preset_match
      bindings: {position: robot/south/grasp/qpos}
      params: {preset: open, tolerance: 0.005}
final_acceptance: [released]
""")
        payload["evaluation"] = {"component": str(evaluation)}
    # Share the process renderer with the other native simulation tests.
    payload.pop("renderer", None)
    cfg = config_to_cfg(payload, source_path=source)
    cfg.record_trajectory = True
    cfg.trajectory_auto_save = False
    cfg.init_rollout_buffer = False
    env = make(payload["id"], cfg=cfg)
    try:
        yield env
    finally:
        env.close()
        gc.collect()


def test_calibrated_task_program(calibrated_env: EmbodiedEnv, tmp_path: Path) -> None:
    """Run native IK, idle holds, a synchronized pair and dynamic replay."""
    env = calibrated_env
    env.reset(seed=42, options={"save_data": False})
    result = execute_demo_episode(env)
    assert result.completed and result.all_success
    final = env.robot.get_qpos().clone()
    # The resources, native robots and packed calibration have three different orders.
    goals = {
        "unit_c": [1.18824583, -0.32668986, 0.73236818],
        "unit_b": [-0.56813049, -1.06439149, 0.78777063],
        "unit_a": [-0.60722595, 0.84645325, 0.78777063],
    }
    for uid, goal in goals.items():
        robot = env.robots[uid]
        planned = robot.compute_fk(
            robot.get_qpos("arm", target=True), name="arm", to_matrix=True
        )
        actual = robot.get_link_pose("ee_link", to_matrix=True)
        assert (planned[:, :3, 3] - torch.tensor(goal)).norm(dim=1).max() < 1e-5
        assert (actual[:, :3, 3] - torch.tensor(goal)).norm(dim=1).max() < 0.008
    path = tmp_path / "expert.pt"
    env.save_trajectory(str(path))
    trajectory = load_trajectory(path)
    actions = trajectory["actions"]
    assert actions.shape == (2, 100, 18)
    # No idle drift from gravity, no second zero subtraction between segments.
    torch.testing.assert_close(
        actions[:, :50, :12], actions[:, :1, :12].expand(-1, 50, -1)
    )
    torch.testing.assert_close(
        actions[:, 50:, 12:], actions[:, 49:50, 12:].expand(-1, 50, -1)
    )
    assert not torch.allclose(actions[0, -1], actions[1, -1])
    replay = ReplayWrapper(env, trajectory, mode="dynamic")
    replay.reset(seed=999, options={"save_data": False})
    for _ in range(result.length):
        replay.step(None)
    torch.testing.assert_close(env.robot.get_qpos(), final, atol=1e-5, rtol=0)


def test_physical_rows_and_collision_gate(
    calibrated_env: EmbodiedEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bind collision decisions, drive holds and the runtime lifetime to physical rows."""
    env = calibrated_env
    env.reset(seed=42, options={"save_data": False})
    # Use the live registered gate and real collision meshes. Move just one
    # validation root over its peer, without teleporting simulation objects.
    integration = env.cfg.task_program.integration
    selected = env.task_program_adapter.for_env_ids((1, 0)).assemble_runtime(
        integration
    )
    rows = torch.tensor([1, 0])
    with pytest.raises(ValueError, match="row order"):
        selected.command_sink.wait_hold(rows.flip(0))
    hold = selected.command_sink.wait_hold(rows)
    torch.testing.assert_close(hold.value, env.robot.get_qpos(target=True)[rows])
    assert hold.calibration_ids == tuple(env.calibration.sample_id(i) for i in (1, 0))
    # An evaluation rejection must keep the physical drive target exactly once.
    process_hold = selected.command_sink._post_policy_action(
        env._process_hold_qpos()[rows]
    )
    torch.testing.assert_close(process_hold.value, hold.value)
    commands = tuple(
        EndpointCommand(
            target=JointPositionTarget(key, (col,)),
            payload=JointPositionPayload(
                positions=env.robots[uid].get_qpos(target=True)[rows, :1]
            ),
        )
        for uid, key, col in (("unit_b", "west_arm", 0), ("unit_a", "east_arm", 6))
    )

    def frame(*items: EndpointCommand) -> RuntimeCommandFrame:
        return RuntimeCommandFrame(
            commands=items,
            active_mask=torch.ones(2, dtype=torch.bool),
            env_ids=rows,
            hold_duration=torch.full((2,), env.step_dt),
        )

    gate = selected.parallel_safety_validator
    lanes = {"west": frame(commands[0]), "east": frame(commands[1])}
    # The last active lane is still checked against the idle arm.
    gate.validate(branch_frames={"west": lanes["west"]}, merged_frame=lanes["west"])
    gate.validate(branch_frames=lanes, merged_frame=frame(*commands))
    # A narrower bound for one world must apply to the existing gate.
    native = env.robots["unit_b"]
    saved = native.body_data.qpos_limits[1, :1].clone()
    narrowed = saved.clone()
    narrowed[0, 1] = commands[0].payload.positions[0, 0] - 0.01
    try:
        native.set_qpos_limits(narrowed, joint_ids=[0], env_ids=[1])
        with pytest.raises(ParallelSafetyError, match="physical joint limits"):
            gate.validate(branch_frames=lanes, merged_frame=frame(*commands))
    finally:
        native.set_qpos_limits(saved, joint_ids=[0], env_ids=[1])
    with monkeypatch.context() as patch:
        poses = env.robots["unit_a"].get_local_pose(True).clone()
        poses[1] = env.robots["unit_b"].get_local_pose(True)[1]
        patch.setattr(env.robots["unit_a"], "get_local_pose", lambda *_: poses)
        with pytest.raises(ParallelSafetyError, match="Collision in env 1"):
            gate.validate(
                branch_frames={"west": lanes["west"]}, merged_frame=lanes["west"]
            )
        with pytest.raises(ParallelSafetyError, match="Collision in env 1"):
            gate.validate(branch_frames=lanes, merged_frame=frame(*commands))
    with monkeypatch.context() as patch:
        patch.setattr(env.robots["unit_a"].cfg, "body_scale", (2.0,) * 3)
        with pytest.raises(ValueError, match="scale"):
            env.task_program_adapter.for_env_ids((0,)).assemble_runtime(integration)
    kept = env.task_program_adapter.for_env_ids((0,)).assemble_runtime(integration)
    # A replay may reuse the same sample ID after a physical reset.
    env.reset(
        options={
            "reset_ids": [1],
            "save_data": False,
            "calibration_replay": {1: env.calibration.metadata(1)},
        }
    )
    with pytest.raises(RuntimeError, match="Stale Task Program"):
        selected.command_sink.wait_hold(rows)
    torch.testing.assert_close(
        kept.command_sink.wait_hold(torch.tensor([0])).value,
        env.robot.get_qpos(target=True)[:1],
    )
    retired = weakref.ref(gate)
    del selected, gate
    gc.collect()
    assert retired() is None


@pytest.mark.parametrize("calibrated_env", ["calibrated_pick"], indirect=True)
def test_calibrated_grasps_and_obstacles(
    calibrated_env: EmbodiedEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use identical native hand names, real pad contacts, obstacles and mimic joints."""
    env = calibrated_env
    env.reset(seed=42, options={"save_data": False})
    from embodichain.lab.gym.envs.managers.observations import _get_evaluation_state

    for quantity in ("qpos", "command"):
        sample = _get_evaluation_state(env, {}, field=f"robot/south_eef/{quantity}")
        assert sample.descriptor.joint_names == ("fr3_finger_joint1",)
        torch.testing.assert_close(
            sample.values,
            env.robots["south_fr3"].get_qpos(name="eef", target=quantity == "command"),
        )
    assert env.calibration.parts["south_eef"] == [7]
    assert env.calibration.parts["north_eef"] == [15]
    assert all(r.get_qpos().shape == (2, 9) for r in env.robots.values())
    bridge = env.task_program_adapter.for_env_ids((1, 0)).assemble_runtime(
        env.cfg.task_program.integration
    )
    rows = torch.tensor([1, 0])
    hold = bridge.command_sink.wait_hold(rows)
    assert hold.value.shape == (2, 16)
    frame = RuntimeCommandFrame(
        commands=(
            EndpointCommand(
                target=JointPositionTarget("south_eef", (7,)),
                payload=JointPositionPayload(positions=hold.value[:, 7:8]),
            ),
        ),
        active_mask=torch.ones(2, dtype=torch.bool),
        env_ids=rows,
        hold_duration=torch.full((2,), env.step_dt),
    )
    bridge.command_sink.send(frame, timeout=1.0)
    emitted = bridge.command_sink.pop()
    torch.testing.assert_close(bridge.command_sink.wait_hold(rows).value, emitted.value)
    # Reuse the same scene model. A moving obstacle in just one physical row
    # must stop an otherwise valid serial command before it reaches Gym.
    rail = env.sim.get_rigid_object("south_rail")
    blocked = rail.get_local_pose(True).clone()
    blocked[1, :3, 3] = env.robots["south_fr3"].get_link_pose(
        "fr3_hand", to_matrix=True
    )[1, :3, 3]
    with monkeypatch.context() as patch:
        patch.setattr(rail, "get_local_pose", lambda *_: blocked)
        with pytest.raises(ParallelSafetyError, match="Collision in env 1.*south_rail"):
            bridge.command_sink.wait_hold(rows)
    result = execute_demo_episode(env)
    assert result.completed and result.all_success
    path = tmp_path / "stacks.pt"
    env.save_trajectory(str(path))
    trajectory = load_trajectory(path)
    actions = trajectory["actions"]
    assert actions.shape == (2, result.length, 16)
    objects = trajectory["states"]["rigid_objects"]
    final = {}
    for side, col in (("south", 7), ("north", 15)):
        assert (actions[:, :, col].amin(dim=1) < 0.01).all()
        cube = objects[side + "_cube"]["pose"][..., :3]
        stand = objects[side + "_stand"]["pose"][..., :3]
        rail = objects[side + "_rail"]["pose"][..., :3]
        # Bound all cube orientations by the circumscribed sphere.
        crossing = (cube[..., 1] - rail[..., 1]).abs() < 0.015 + 0.044
        assert crossing.any(dim=1).all()
        assert ((cube[..., 2] - rail[..., 2])[crossing] > 0.020 + 0.044).all()
        torch.testing.assert_close(
            cube[:, -1] - stand[:, -1],
            cube.new_tensor([0.0, 0.0, 0.05]).expand(2, -1),
            atol=0.006,
            rtol=0,
        )
        final[side] = (
            env.sim.get_rigid_object(side + "_cube")
            .get_local_pose(True)[:, :3, 3]
            .clone()
        )
    replay = ReplayWrapper(env, trajectory, mode="dynamic")
    replay.reset(seed=999, options={"save_data": False})
    for _ in range(result.length):
        replay.step(None)
    for side, expected in final.items():
        actual = env.sim.get_rigid_object(side + "_cube").get_local_pose(True)[:, :3, 3]
        torch.testing.assert_close(actual, expected, atol=0.003, rtol=0)
