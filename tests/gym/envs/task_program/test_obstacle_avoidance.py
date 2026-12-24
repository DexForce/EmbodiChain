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
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.atomic_skills import (
    TaskState,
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
def test_parallel_transit(crossing: bool, tmp_path: Path) -> None:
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
    finally:
        env.close()
        SimulationManager.flush_cleanup_queue()
