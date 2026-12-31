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

import pytest
import torch

from embodichain.learning.inference.neural_planning import (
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

    mimic_ids = ()
    mimic_parents = ()
    mimic_multipliers = ()

    def get_qvel_limits(self, *, joint_ids):
        return torch.full((self.num_instances, len(joint_ids)), 4.0)

    def compute_fk(self, qpos, name, env_ids, to_matrix):
        self.fk_rows.append((name, tuple(env_ids), qpos.clone()))
        pose = self.get_link_pose("base", env_ids, True)
        pose[:, 0, 3] += qpos[:, 1]
        return pose @ self.tcp

    def compute_batch_fk(self, qpos, name, env_ids=None, to_matrix=True):
        rows = tuple(range(self.num_instances)) if env_ids is None else tuple(env_ids)
        base = (
            self.get_link_pose("base", rows, True)[:, None]
            .expand(-1, qpos.shape[1], -1, -1)
            .clone()
        )
        base[:, :, 0, 3] += qpos[:, :, 1]
        return base @ self.tcp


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
    result = planner.plan_multi_part(targets, options, synchronize_waypoints=True)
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


def test_retiming_defaults_follow_scene_order_and_partial_requests(scene):
    """The left arm exposes the model joints (a,b) in scene order (b,a)."""
    planner, _, provider = scene
    provider.model_spec = replace(
        provider.model_spec,
        velocity_limit_rad_s=(0.05, 0.5),
        acceleration_limit_rad_s2=(0.3, 2.0),
    )
    provider.trajectory_options = NeuralTrajectoryOptions(constraints={})
    base_plan = provider.plan

    def move_a_only(request):
        output = base_plan(request)
        output.positions[:, 1, 1] = output.positions[:, 0, 1]
        return output

    provider.plan = move_a_only
    target = [PlanState.from_qpos(torch.tensor([[0.0, 0.1]]).repeat(2, 1))]

    def plan(limits):
        return planner.plan(
            target, NeuralPlanOptions(control_part="left", constraints=limits)
        )

    # A speed-only override must leave the acceleration default for a in column 1.
    partial = plan({"velocity": [0.4, 0.4]})
    explicit = plan({"velocity": [0.4, 0.4], "acceleration": [2.0, 0.3]})
    assert partial.is_all_success()
    torch.testing.assert_close(partial.duration, explicit.duration)
    assert (plan(None).duration > partial.duration).all()


def test_policy_limits_follow_packed_scene_rows_and_joint_order(scene):
    """One arm opts in, the other retains the model defaults in the same batch."""
    planner, robot, provider = scene
    targets = {
        part: [PlanState.from_qpos(torch.zeros(2, 2))] for part in robot.control_parts
    }
    opts = {
        "left": NeuralPlanOptions(
            constraints={"velocity": [5.0, 0.3]}, apply_limits_to_policy=True
        ),
        "right": NeuralPlanOptions(constraints={"velocity": 0.2}),
    }
    with pytest.raises(ValueError, match="does not support policy limits"):
        planner.plan_multi_part(targets, opts)

    provider.model_spec = replace(
        provider.model_spec,
        supports_policy_limits=True,
        velocity_limit_rad_s=(1.0, 2.0),
        acceleration_limit_rad_s2=(3.0, 4.0),
    )
    provider.trajectory_options = NeuralTrajectoryOptions(
        constraints={"acceleration": [0.8, 1.5]}
    )
    planner.plan_multi_part(targets, opts, synchronize_waypoints=True)
    # The scene uses (b, a). The robot caps b at 4.0 in the selected rows.
    torch.testing.assert_close(
        provider.request.velocity_limit,
        torch.tensor([[0.3, 4.0]] * 2 + [[1.0, 2.0]] * 2),
    )
    torch.testing.assert_close(
        provider.request.acceleration_limit,
        torch.tensor([[1.5, 0.8]] * 2 + [[3.0, 4.0]] * 2),
    )
    opts["left"].constraints = {"velocity": [[-0.5, 0.3], [-1.0, 1.0]]}
    with pytest.raises(ValueError, match="symmetric"):
        planner.plan_multi_part(targets, opts)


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


def test_part_reference_offset_precedes_model_offset_for_goals_and_fk(scene):
    planner, robot, provider = scene
    provider.model_spec = replace(
        provider.model_spec, reference_offset=(0.3, 0, 0, 0, 0, 0, 1)
    )
    # Rotate the right mount 90 degrees about Z. The model's +X offset
    # therefore lies along scene +Y, independent of the selected arena.
    mount = [0, 2, 0, 0, 0, 0.5**0.5, 0.5**0.5]
    provider.scene_bindings["right"] = replace(
        provider.scene_bindings["right"], reference_offset=mount
    )
    mount[1] = 99
    base = robot.get_link_pose("base", (2, 0), True)
    pose = base.clone()
    pose[:, 0, 3] += 1
    planner.plan_multi_part(
        {part: [PlanState.from_xpos(pose)] for part in ("left", "right")},
        synchronize_waypoints=True,
    )
    expected = torch.tensor([[0.7, 0, 0], [-2.3, -1, 0]]).repeat_interleave(2, dim=0)
    torch.testing.assert_close(provider.request.goal_position[:, 0], expected)
    reference, _ = planner.scene_transforms("right")
    torch.testing.assert_close(reference @ base, provider.pose[2:])
    torch.testing.assert_close(
        provider.pose[2:, :3, 3], torch.tensor([[-2.3, 0, 0]]).expand(2, -1)
    )


@pytest.mark.parametrize(
    "offset",
    [IDENTITY[:-1], (float("nan"), *IDENTITY[1:]), (0,) * 7, (*IDENTITY[:-1], 2)],
)
def test_invalid_binding_reference_offset(offset):
    with pytest.raises(ValueError, match="reference_offset"):
        NeuralSceneBinding(reference_offset=offset)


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
        planner.plan_multi_part(
            {"left": goals, "right": goals * 2}, synchronize_waypoints=True
        )
    robot.tcp[0, 0] = 2
    with pytest.raises(ValueError, match="rigid"):
        planner.plan(goals, NeuralPlanOptions(control_part="left"))


def test_public_registry_and_missing_provider_are_explicit(monkeypatch):
    import embodichain.planner_registry as registry

    monkeypatch.setattr(registry, "_PROVIDERS", dict(registry._PROVIDERS))
    assert resolve_planner_type("neural") == (NeuralPlanner, NeuralPlannerCfg)
    with pytest.raises(RuntimeError, match="register_neural_provider"):
        create_neural_provider("not-installed-test-provider", {}, device="cpu")
    with pytest.raises(ValueError, match="provider"):
        NeuralPlanner(NeuralPlannerCfg(robot_uid="robot", provider_config={}))

    class _ClassFactory:
        @classmethod
        def build(cls, config, *, device):
            return config, device

    register_neural_provider("unit-test-provider", _ClassFactory.build)
    # Re-registering the same @classmethod factory is idempotent.
    register_neural_provider("unit-test-provider", _ClassFactory.build)
    assert create_neural_provider("unit-test-provider", {"x": 1}, device="cpu") == (
        {"x": 1},
        "cpu",
    )
    with pytest.raises(ValueError, match="already registered"):
        register_neural_provider("unit-test-provider", lambda **kwargs: None)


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
    results = planner.plan_multi_part(targets, synchronize_waypoints=True)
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


def test_neural_provider_name_conflicts_require_an_explicit_choice(monkeypatch):
    """Two installed providers with the same key cannot silently shadow each other."""
    import embodichain.planner_registry as registry

    def unexpected_load():
        pytest.fail("An ambiguous provider should not be imported")

    candidates = [SimpleNamespace(name="nmg", load=unexpected_load) for _ in range(2)]
    monkeypatch.setattr(registry, "_PROVIDERS", {})
    monkeypatch.setattr(registry.metadata, "entry_points", lambda **kw: candidates)
    with pytest.raises(ValueError, match="Multiple entry points"):
        create_neural_provider("nmg", {}, device="cpu")
    register_neural_provider("nmg", lambda cfg, *, device: device)
    assert create_neural_provider("nmg", {}, device="cpu") == "cpu"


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


def test_independent_multi_part_fixed_batch_fallback_and_motion_generator_integration(
    monkeypatch,
):
    """MotionGenerator.generate_multi_part supports unequal goals and fixed-batch fallback."""
    from embodichain.lab.sim.motion.motion_generator import (
        MotionGenCfg,
        MotionGenOptions,
        MotionGenerator,
    )
    import embodichain.lab.sim.motion.planners.neural_planner as module

    robot = FakeRobot()
    robot.num_instances = 2
    robot.get_qpos = lambda name=None: torch.zeros(2, 4 if name is None else 2)
    calls: list[
        tuple[tuple[tuple[str, int], ...], tuple[tuple[int, ...], ...], list[int]]
    ] = []

    class VariableGoalProvider(FakeProvider):
        def plan(self, request):
            calls.append((request.row_map, request.groups, request.goal_count.tolist()))
            batch = len(request.row_map)
            max_k = request.goal_joint_position.shape[1]
            steps = [request.initial_q + 0.1 * i for i in range(max_k + 1)]
            path = torch.stack(steps, dim=1)
            arrivals = torch.full((batch, max_k), -1, dtype=torch.int64)
            lengths = torch.empty((batch,), dtype=torch.int64)
            for row_i, count in enumerate(request.goal_count.tolist()):
                arrivals[row_i, :count] = torch.arange(1, count + 1, dtype=torch.int64)
                lengths[row_i] = count + 1
            return NeuralPlanOutput(
                path,
                lengths,
                arrivals,
                arrivals.clone(),
                torch.ones(batch, dtype=torch.bool),
                torch.ones(batch, dtype=torch.int64),
                1,
            )

    provider = VariableGoalProvider()
    provider.model_spec = replace(provider.model_spec, batch_size_range=(1, None))
    monkeypatch.setattr(
        SimulationManager,
        "get_instance",
        lambda *_: SimpleNamespace(get_robot=lambda uid: robot),
    )
    monkeypatch.setattr(
        module, "create_neural_provider", lambda *args, **kwargs: provider
    )

    gen = MotionGenerator(
        MotionGenCfg(
            planner_cfg=NeuralPlannerCfg(
                robot_uid="robot", provider="test", provider_config={}
            )
        )
    )
    g1 = PlanState.from_qpos(torch.tensor([[0.1, 0.2], [0.2, 0.3]]))
    g2 = PlanState.from_qpos(torch.tensor([[0.3, 0.4], [0.4, 0.5]]))

    single = gen.generate([g1], MotionGenOptions(control_part="left"))
    assert single.positions.shape == (2, 2, 2)
    assert single.xpos_list is not None and single.xpos_list.shape == (2, 2, 4, 4)

    calls.clear()
    multi = gen.generate_multi_part(
        {"left": [g1], "right": [g1, g2]},
        {
            "left": MotionGenOptions(control_part="left"),
            "right": MotionGenOptions(control_part="right"),
        },
    )
    assert len(calls) == 1
    assert calls[0][1] == ((0,), (1,), (2,), (3,))
    assert calls[0][2] == [1, 1, 2, 2]
    assert multi["left"].waypoint_indices.shape == (2, 1)
    assert multi["right"].waypoint_indices.shape == (2, 2)
    assert multi["left"].xpos_list is not None and multi["right"].xpos_list is not None

    # Fixed-batch (2, 2) falls back to sequential per-part planning on independent requests.
    provider.model_spec = replace(provider.model_spec, batch_size_range=(2, 2))
    calls.clear()
    fallback = gen.generate_multi_part(
        {"left": [g1], "right": [g1, g2]},
        {
            "left": MotionGenOptions(control_part="left"),
            "right": MotionGenOptions(control_part="right"),
        },
    )
    assert len(calls) == 2
    assert set(fallback) == {"left", "right"}

    # Direct planner fallback also fills omitted control_part without mutating caller options,
    # while still rejecting conflicting explicit control_part values.
    calls.clear()
    unnamed_opts = {"left": NeuralPlanOptions(), "right": NeuralPlanOptions()}
    direct_fallback = gen.planner.plan_multi_part(
        {"left": [g1], "right": [g1, g2]},
        unnamed_opts,
    )
    assert len(calls) == 2
    assert set(direct_fallback) == {"left", "right"}
    assert unnamed_opts["left"].control_part is None
    assert unnamed_opts["right"].control_part is None
    with pytest.raises(ValueError, match="control_part disagrees with request key"):
        gen.planner.plan_multi_part(
            {"left": [g1], "right": [g1, g2]},
            {
                "left": NeuralPlanOptions(control_part="right"),
                "right": NeuralPlanOptions(control_part="right"),
            },
        )


def test_neural_planner_retiming_precision_holds_zero_accel_and_failed_row_hold(scene):
    """Retiming preserves float64, zero-accel joints, length-1 holds, and failed start holds."""
    planner, robot, provider = scene
    start = torch.tensor([[-1.2, 0.4], [-0.8, 0.3]])

    # 1. Stationary zero-acceleration joint + length-1 hold in row 0, moving row 1.
    def hold_and_move_plan(request):
        q0 = request.initial_q
        q1 = q0.clone()
        # Only policy column 0 (scene joint *_a, scene col 1) moves on row 1; row 0 holds.
        q1[1::2, 0] += 0.2
        path = torch.stack((q0, q1), dim=1)
        lengths = torch.tensor([1, 2] * (len(request.row_map) // 2), dtype=torch.int64)
        arrivals = torch.tensor(
            [[0], [1]] * (len(request.row_map) // 2), dtype=torch.int64
        )
        return NeuralPlanOutput(
            path,
            lengths,
            arrivals,
            arrivals.clone(),
            torch.ones(len(request.row_map), dtype=torch.bool),
            torch.ones(len(request.row_map), dtype=torch.int64),
            1,
        )

    provider.plan = hold_and_move_plan
    constraints = {
        "velocity": [1.5, 1.5],
        "acceleration": [0.0, 2.0],  # scene col 0 is stationary (0.0 accel allowed)
    }
    targets = {part: [PlanState.from_qpos(start)] for part in ("left", "right")}
    opts = {
        part: NeuralPlanOptions(
            control_part=part, start_qpos=start, constraints=constraints
        )
        for part in ("left", "right")
    }
    retimed = planner.plan_multi_part(targets, opts, synchronize_waypoints=True)
    for part in ("left", "right"):
        res = retimed[part]
        assert res.positions.dtype == torch.float64
        assert res.success.tolist() == [True, True]
        assert (
            res.xpos_list is not None
            and res.xpos_list.shape[:2] == res.positions.shape[:2]
        )
        torch.testing.assert_close(res.positions[0, 0], start[0].to(torch.float64))
    assert retimed["left"].dt is not retimed["right"].dt
    assert retimed["left"].waypoint_indices is not retimed["right"].waypoint_indices

    # 2. Width-1 single-sample tensor also retimes without ValueError.
    def width_one_plan(request):
        q0 = request.initial_q[:, None, :]
        n = len(request.row_map)
        arrivals = torch.zeros((n, 1), dtype=torch.int64)
        return NeuralPlanOutput(
            q0,
            torch.ones(n, dtype=torch.int64),
            arrivals,
            arrivals.clone(),
            torch.ones(n, dtype=torch.bool),
            torch.zeros(n, dtype=torch.int64),
            1,
        )

    provider.plan = width_one_plan
    hold_res = planner.plan(
        [PlanState.from_qpos(start)],
        NeuralPlanOptions(
            control_part="left",
            start_qpos=start,
            constraints={"velocity": 1.0, "acceleration": 2.0},
        ),
    )
    assert hold_res.success.tolist() == [True, True]
    assert hold_res.positions.dtype == torch.float64

    # 3. Failed TOPPRA row (NaN knot in row 1) holds non-zero start_qpos instead of 0.0 rad.
    def failing_row_plan(request):
        q0 = request.initial_q
        q1 = q0 + 0.2
        q1[1, 0] = float("nan")
        path = torch.stack((q0, q1), dim=1)
        arrivals = torch.ones((2, 1), dtype=torch.int64)
        return NeuralPlanOutput(
            path,
            torch.full((2,), 2, dtype=torch.int64),
            arrivals,
            arrivals.clone(),
            torch.ones(2, dtype=torch.bool),
            torch.ones(2, dtype=torch.int64),
            1,
        )

    provider.plan = failing_row_plan
    failed_res = planner.plan(
        [PlanState.from_qpos(start)],
        NeuralPlanOptions(
            control_part="left",
            start_qpos=start,
            constraints={"velocity": 1.0, "acceleration": 2.0},
        ),
    )
    assert failed_res.success.tolist() == [True, False]
    torch.testing.assert_close(
        failed_res.positions[1],
        start[1].to(torch.float64).expand_as(failed_res.positions[1]),
    )
    assert torch.count_nonzero(failed_res.velocities[1]) == 0
    assert torch.count_nonzero(failed_res.accelerations[1]) == 0
    assert torch.count_nonzero(failed_res.dt[1]) == 0
    assert failed_res.waypoint_indices[1].tolist() == [-1]
    assert torch.isnan(failed_res.policy_rollout_positions[1]).any()

    # 4. Non-leaf autograd tensors in constraints / start_qpos snapshot cleanly on construction and copy.
    raw_vel = torch.ones(2, requires_grad=True)
    raw_acc = torch.ones(2, requires_grad=True)
    raw_start = torch.tensor([[-1.2, 0.4], [-0.8, 0.3]], requires_grad=True)
    computed_opts = NeuralPlanOptions(
        start_qpos=1.0 * raw_start,
        constraints={"velocity": 1.5 * raw_vel, "acceleration": 2.0 * raw_acc},
    )
    assert not computed_opts.start_qpos.requires_grad
    assert not computed_opts.constraints["velocity"].requires_grad
    assert not computed_opts.constraints["acceleration"].requires_grad
    provider.plan = width_one_plan
    computed_res = planner.plan(
        [PlanState.from_qpos(start)],
        planner.with_motion_context(computed_opts, control_part="left"),
    )
    assert computed_res.success.tolist() == [True, True]


@pytest.mark.parametrize("request_bounds", [False, True], ids=["planner", "request"])
@pytest.mark.parametrize("planner_type", ["neural", "custom_neural"])
def test_motion_generator_retimes_registered_neural_planner_types(
    monkeypatch, request_bounds: bool, planner_type: str
):
    """Registered NeuralPlanner keys honor retiming, request caps, and zero-accel stationary joints."""
    import embodichain.lab.sim.motion.planners.neural_planner as module
    import embodichain.planner_registry as registry
    from embodichain.lab.sim.motion.motion_generator import (
        MotionGenCfg,
        MotionGenOptions,
        MotionGenerator,
    )

    robot = FakeRobot()
    robot.num_instances = 1
    provider = FakeProvider()
    bounds = {"velocity": [1.5, 1.5], "acceleration": [0.0, 2.0]}
    if not request_bounds:
        provider.trajectory_options = NeuralTrajectoryOptions(constraints=bounds)

    def one_moving_joint_plan(request):
        q0 = request.initial_q
        q1 = q0.clone()
        # Policy col 0 maps to scene joint left_a (col 1); scene col 0 (left_b) stays stationary.
        q1[:, 0] += 0.2
        path = torch.stack((q0, q1), dim=1)
        arrivals = torch.ones((len(request.row_map), 1), dtype=torch.int64)
        return NeuralPlanOutput(
            path,
            torch.full((len(request.row_map),), 2, dtype=torch.int64),
            arrivals,
            arrivals.clone(),
            torch.ones(len(request.row_map), dtype=torch.bool),
            torch.ones(len(request.row_map), dtype=torch.int64),
            1,
        )

    provider.plan = one_moving_joint_plan
    monkeypatch.setattr(registry, "_PLANNERS", dict(registry._PLANNERS))
    MotionGenerator.register_planner_type(
        "custom_neural", NeuralPlanner, NeuralPlannerCfg
    )
    monkeypatch.setattr(
        SimulationManager,
        "get_instance",
        lambda *_: SimpleNamespace(get_robot=lambda uid: robot),
    )
    monkeypatch.setattr(
        module, "create_neural_provider", lambda *args, **kwargs: provider
    )

    gen = MotionGenerator(
        MotionGenCfg(
            planner_cfg=NeuralPlannerCfg(
                planner_type=planner_type,
                robot_uid="robot",
                provider="test",
                provider_config={},
            )
        )
    )
    plan_opts = NeuralPlanOptions(constraints=bounds) if request_bounds else None
    result = gen.generate(
        [PlanState.from_qpos(torch.tensor([[0.0, 0.2]]))],
        MotionGenOptions(
            control_part="left",
            plan_opts=plan_opts,
            velocity_limit=1.0,
            acceleration_limit=1.5,
        ),
    )
    assert result.success.tolist() == [True]
    assert result.positions.dtype == torch.float64
    assert torch.all(result.velocities.abs() <= 1.0 + 1e-5)
    assert torch.all(result.accelerations[:, :, 0].abs() <= 1e-6)
    assert torch.all(result.accelerations[:, :, 1].abs() <= 1.5 + 1e-4)


def test_single_robot_1d_start_qpos_and_device_conversion(monkeypatch):
    """Single-robot 1D start_qpos (e.g. with PlanState.single) normalizes shape, dtype, and device."""
    import embodichain.lab.sim.motion.planners.neural_planner as module

    robot = FakeRobot()
    robot.num_instances = 1
    provider = FakeProvider()
    monkeypatch.setattr(
        SimulationManager,
        "get_instance",
        lambda *_: SimpleNamespace(get_robot=lambda uid: robot),
    )
    monkeypatch.setattr(
        module, "create_neural_provider", lambda *args, **kwargs: provider
    )
    planner = NeuralPlanner(
        NeuralPlannerCfg(robot_uid="robot", provider="test", provider_config={})
    )
    res = planner.plan(
        [PlanState.single(qpos=torch.tensor([0.5, 0.7]))],
        NeuralPlanOptions(
            control_part="left",
            start_qpos=torch.tensor([0.3, -0.2], dtype=torch.float64),
        ),
    )
    assert res.success.tolist() == [True]
    # Scene left_b=0.3 (col 0), left_a=-0.2 (col 1) -> policy order ("a", "b") = [-0.2, 0.3].
    torch.testing.assert_close(
        provider.request.initial_q, torch.tensor([[-0.2, 0.3]], dtype=torch.float32)
    )
    with pytest.raises(ValueError, match="start_qpos"):
        planner.plan(
            [PlanState.single(qpos=torch.tensor([0.5, 0.7]))],
            NeuralPlanOptions(
                control_part="left", start_qpos=torch.tensor([0.1, 0.2, 0.3])
            ),
        )
    with pytest.raises(ValueError, match="start_qpos"):
        planner.plan(
            [PlanState.single(qpos=torch.tensor([0.5, 0.7]))],
            NeuralPlanOptions(
                control_part="left", start_qpos=torch.tensor([float("nan"), 0.2])
            ),
        )
    robot.num_instances = 2
    with pytest.raises(ValueError, match="start_qpos"):
        planner.plan(
            [PlanState.from_qpos(torch.zeros(2, 2))],
            NeuralPlanOptions(
                control_part="left", start_qpos=torch.tensor([0.3, -0.2])
            ),
        )
