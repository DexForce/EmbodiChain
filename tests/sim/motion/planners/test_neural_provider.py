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

"""Generic provider routing and registry tests without a simulator scene."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import subprocess
import sys

import pytest
import torch

from embodichain.neural_planning import (
    NeuralModelSpec,
    NeuralPlanOutput,
    NeuralSceneBinding,
    NeuralTrajectoryOptions,
)
from embodichain.planner_registry import (
    create_neural_provider,
    register_neural_provider,
    resolve_planner_type,
)
from embodichain.lab.sim.motion.planners import (
    NeuralPlanner,
    NeuralPlannerCfg,
    NeuralPlanOptions,
    PlanState,
)
from embodichain.lab.sim.sim_manager import SimulationManager

pytestmark = pytest.mark.no_sim
IDENTITY = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


class FakeRobot:
    device = torch.device("cpu")
    num_instances = 3
    joint_names = ["left_b", "left_a", "right_b", "right_a"]
    control_parts = {"left": [0, 1], "right": [2, 3]}

    def __init__(self):
        self.fk_rows = []
        self.tcp = torch.eye(4)

    def get_joint_ids(self, name):
        return self.control_parts[name]

    def get_qpos(self, name=None):
        return torch.zeros(3, 4 if name is None else 2)

    def get_qpos_limits(self, name, env_ids):
        return torch.tensor([-2.0, 2.0]).repeat(len(env_ids), 2, 1)

    def get_solver(self, name):
        return SimpleNamespace(end_link_name=f"{name}_tool", get_tcp=lambda: self.tcp)

    def get_link_pose(self, name, env_ids, to_matrix):
        result = torch.eye(4).repeat(len(env_ids), 1, 1)
        result[:, 0, 3] = torch.tensor(env_ids) * 10
        return result

    def compute_fk(self, qpos, name, env_ids, to_matrix):
        self.fk_rows.append((name, tuple(env_ids), qpos.clone()))
        pose = self.get_link_pose("base", env_ids, True)
        pose[:, 0, 3] += qpos[:, 1]
        return pose @ self.tcp


class FakeProvider:
    def __init__(self):
        self.model_spec = NeuralModelSpec(
            "digest",
            ("a", "b"),
            (-2.0, -2.0),
            (2.0, 2.0),
            "base",
            IDENTITY,
            "tool",
            IDENTITY,
            ("joint", "position", "orientation", "pose"),
            1,
            12,
            (1, 32),
        )
        self.scene_bindings = {
            part: NeuralSceneBinding(
                (f"{part}_a", f"{part}_b"), f"{part}_base", f"{part}_tool"
            )
            for part in ("left", "right")
        }
        self.trajectory_options = NeuralTrajectoryOptions()
        self.request = None
        self.closed = False

    def plan(self, request):
        self.request = request
        self.pose = request.forward_kinematics(request.initial_q)
        batch = len(request.row_map)
        path = torch.stack((request.initial_q, request.initial_q + 0.1), 1)
        arrivals = torch.ones(batch, 1, dtype=torch.int64)
        return NeuralPlanOutput(
            path,
            torch.full((batch,), 2),
            arrivals,
            arrivals.clone(),
            torch.ones(batch, dtype=torch.bool),
            torch.ones(batch, dtype=torch.int64),
            1,
        )

    def close(self):
        self.closed = True


@pytest.fixture
def scene(monkeypatch):
    robot, provider = FakeRobot(), FakeProvider()
    monkeypatch.setattr(
        SimulationManager,
        "get_instance",
        lambda *_: SimpleNamespace(get_robot=lambda uid: robot),
    )
    import embodichain.lab.sim.motion.planners.neural_planner as module

    monkeypatch.setattr(
        module, "create_neural_provider", lambda *args, **kwargs: provider
    )
    planner = NeuralPlanner(
        NeuralPlannerCfg(robot_uid="robot", provider="test", provider_config={})
    )
    planner._planning_env_ids = (2, 0)
    return planner, robot, provider


def test_selected_physical_rows_joint_order_and_synchronized_groups(scene):
    planner, robot, provider = scene
    start = torch.tensor([[0.3, 0.1], [0.4, 0.2]])
    targets = {part: [PlanState.from_qpos(start + 0.2)] for part in ("left", "right")}
    options = {
        part: NeuralPlanOptions(control_part=part, start_qpos=start) for part in targets
    }
    result = planner.plan_multi_part(targets, options)
    request = provider.request
    assert request.row_map == (("left", 2), ("left", 0), ("right", 2), ("right", 0))
    assert request.groups == ((0, 2), (1, 3))
    torch.testing.assert_close(request.initial_q[:2], start[:, [1, 0]])
    torch.testing.assert_close(
        provider.pose[:, 0, 3], torch.tensor([0.1, 0.2, 0.1, 0.2])
    )
    assert [(part, rows) for part, rows, _ in robot.fk_rows] == [
        ("left", (2, 0)),
        ("right", (2, 0)),
    ]
    torch.testing.assert_close(result["left"].positions[:, 0], start)
    torch.testing.assert_close(result["right"].positions[:, 1], start + 0.1)
    assert result["left"].policy_batching["actor_batch_size"] == 4
    result["left"].positions.fill_(99)
    assert result["left"].policy_rollout_positions.max() < 1
    assert result["right"].positions.max() < 1


def test_reference_and_tcp_offsets_preserve_model_physical_semantics(scene):
    planner, robot, provider = scene
    provider.model_spec = replace(
        provider.model_spec,
        reference_offset=(0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        tcp_offset=(0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    )
    robot.tcp[0, 3] = 0.1
    pose = robot.get_link_pose("base", (2, 0), True)
    pose[:, 0, 3] += 1
    planner.plan([PlanState.from_xpos(pose)], NeuralPlanOptions(control_part="left"))
    torch.testing.assert_close(
        provider.request.goal_position[..., 0], torch.full((2, 1), 0.8)
    )
    torch.testing.assert_close(
        provider.pose[:, 0, 3], torch.full((2,), -0.1), atol=2e-6, rtol=0
    )
    with pytest.raises(ValueError, match="Position-only"):
        planner.plan(
            [PlanState.from_xpos(pose)],
            NeuralPlanOptions(control_part="left", waypoint_modalities=["position"]),
        )


def test_mismatched_bindings_batches_goals_and_transforms_fail_at_boundary(scene):
    planner, robot, provider = scene
    goals = [PlanState.from_qpos(torch.zeros(2, 2))]
    provider.scene_bindings = {}
    with pytest.raises(ValueError, match="joint names"):
        planner.plan(goals, NeuralPlanOptions(control_part="left"))
    provider.scene_bindings = FakeProvider().scene_bindings
    provider.model_spec = replace(provider.model_spec, batch_size_range=(1, 1))
    with pytest.raises(ValueError, match="actor batch"):
        planner.plan(goals, NeuralPlanOptions(control_part="left"))
    provider.model_spec = replace(
        provider.model_spec, batch_size_range=(1, 32), goal_capacity=1
    )
    with pytest.raises(ValueError, match="goal_capacity"):
        planner.plan(goals * 2, NeuralPlanOptions(control_part="left"))
    with pytest.raises(ValueError, match="equal goal counts"):
        planner.plan_multi_part({"left": goals, "right": goals * 2})
    with pytest.raises(ValueError, match="always synchronize"):
        planner.plan_multi_part({"left": goals}, synchronize_waypoints=False)
    robot.tcp[0, 0] = 2
    with pytest.raises(ValueError, match="rigid"):
        planner.plan(goals, NeuralPlanOptions(control_part="left"))


def test_public_registry_and_missing_provider_are_explicit():
    assert resolve_planner_type("neural") == (NeuralPlanner, NeuralPlannerCfg)
    with pytest.raises(RuntimeError, match="register_neural_provider"):
        create_neural_provider("not-installed-test-provider", {}, device="cpu")

    def factory(config, *, device):
        return config, device

    register_neural_provider("unit-test-provider", factory)
    assert create_neural_provider("unit-test-provider", {"x": 1}, device="cpu") == (
        {"x": 1},
        "cpu",
    )
    with pytest.raises(ValueError, match="already registered"):
        register_neural_provider("unit-test-provider", lambda **kwargs: None)
    code = "import sys; from embodichain.planner_registry import planner_type_names; assert 'neural' in planner_type_names(); assert not any(name.startswith(('embodichain.lab','nmg','onnxruntime','warp','newton')) for name in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_runtime_registered_planner_is_shared_with_task_program(monkeypatch):
    import embodichain.planner_registry as registry
    from embodichain.lab.sim.motion.motion_generator import MotionGenerator
    from embodichain.lab.task_program.integrations._configured_composition import (
        _decode_planner_config,
    )
    from embodichain.lab.task_program.integrations.simulation.environment import (
        _planner_cfg_from_config,
    )
    from embodichain.utils import configclass

    @configclass
    class RegisteredCfg(NeuralPlannerCfg):
        planner_type: str = "registered-test"

    monkeypatch.setattr(registry, "_PLANNERS", dict(registry._PLANNERS))
    MotionGenerator.register_planner_type(
        "registered-test", NeuralPlanner, RegisteredCfg
    )
    declaration = {
        "type": "registered-test",
        "config": {
            "provider": "unloaded-provider",
            "provider_config": {"model": "opaque"},
        },
    }
    decoded = _decode_planner_config(declaration, path="planner")
    config = _planner_cfg_from_config(decoded, robot_uid="robot")
    assert isinstance(config, RegisteredCfg)
    assert config.planner_type == "registered-test"
    assert config.provider_config == {"model": "opaque"}


def test_three_parts_form_complete_scene_groups(scene):
    planner, robot, provider = scene
    robot.joint_names = [*robot.joint_names, "third_b", "third_a"]
    robot.control_parts = {**robot.control_parts, "third": [4, 5]}
    provider.scene_bindings["third"] = NeuralSceneBinding(
        ("third_a", "third_b"), "third_base", "third_tool"
    )
    targets = {
        part: [PlanState.from_qpos(torch.zeros(2, 2))]
        for part in ("left", "right", "third")
    }
    results = planner.plan_multi_part(targets)
    assert provider.request.groups == ((0, 2, 4), (1, 3, 5))
    assert len(results) == 3
    assert results["third"].policy_batching["actor_batch_size"] == 6


def test_provider_discovery_loads_only_requested_entry_point(monkeypatch):
    import embodichain.planner_registry as registry

    loaded = []

    def factory(config, *, device):
        return config

    def load_matching():
        loaded.append("requested")
        return factory

    def load_other():
        raise AssertionError("Unrelated provider was eagerly imported")

    monkeypatch.setattr(registry, "_PROVIDERS", {})
    monkeypatch.setattr(
        registry.metadata,
        "entry_points",
        lambda **kwargs: [
            SimpleNamespace(name="other", load=load_other),
            SimpleNamespace(name="requested", load=load_matching),
        ],
    )
    config = {"nested": {"key": 1}}
    result = registry.create_neural_provider("requested", config, device="cpu")
    result["nested"]["key"] = 2
    assert config["nested"]["key"] == 1
    assert loaded == ["requested"]


def test_tcp_links_accept_only_proven_fixed_joint_transforms(scene, tmp_path):
    import math

    planner, robot, provider = scene
    path = tmp_path / "robot.urdf"
    path.write_text(
        '<robot name="fixture"><link name="left_flange"/><link name="left_tool"/><joint name="tool_mount" type="fixed"><parent link="left_flange"/><child link="left_tool"/><origin xyz="0.1 0 0" rpy="0 0 1.5707963267948966"/></joint></robot>'
    )
    robot.cfg = SimpleNamespace(fpath=str(path))
    provider.scene_bindings["left"] = replace(
        provider.scene_bindings["left"], tcp_link="left_flange"
    )
    provider.model_spec = replace(
        provider.model_spec,
        tcp_offset=(0.1, 0.0, 0.0, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
    )
    reference, tcp = planner.scene_transforms("left")
    torch.testing.assert_close(tcp, torch.eye(4), atol=2e-6, rtol=0)
    tcp.fill_(99)
    torch.testing.assert_close(
        planner.scene_transforms("left")[1], torch.eye(4), atol=2e-6, rtol=0
    )
    path.write_text(path.read_text().replace('type="fixed"', 'type="revolute"'))
    with pytest.raises(ValueError, match="only by fixed joints"):
        planner.scene_transforms("left")
