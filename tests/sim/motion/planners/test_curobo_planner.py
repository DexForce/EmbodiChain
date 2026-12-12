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

"""Unit and smoke tests for the optional cuRobo planner.

Most tests are dependency-free and cover planner configuration, conversion,
validation, generated robot YAML, and mixed collision-world data. The GPU-marked smoke tests
exercise cached in-process planning and CPU-physics interoperability. Full
collision-planning coverage remains in ``test_curobo_integration.py``.
"""

from __future__ import annotations

import importlib
import logging
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from dexsim.types import RigidBodyShape

from embodichain.lab.sim.objects import CollisionShapeDesc
from embodichain.lab.sim.motion.planners import CuroboPlannerCfg, PlanState
from embodichain.lab.sim.motion.planners.curobo import curobo_yaml
from embodichain.lab.sim.motion.planners.curobo.curobo_planner import (
    CuroboPlanOptions,
    CuroboPoseConstraintCfg,
    CuroboPlanner,
    CuroboPlannerCfg as CuroboPlannerCfgDirect,
    CuroboWorldCfg,
    _CuroboBackend,
    _CuroboProfile,
    _configure_curobo_logging,
    _matrix_to_position_quaternion,
    _require_curobo,
    _resolve_curobo_device,
    _torch_cuda_graph_capture_mode,
    _validate_dynamic_obstacles,
)
from embodichain.lab.sim.motion.planners.curobo.curobo_yaml import (
    _curobo_pose_to_components,
    _convex_hull_to_voxel_entry,
    _world_collision_sphere_data,
    generate_curobo_robot_yaml,
    generate_curobo_world_scene,
    visualize_curobo_collision_models,
    visualize_curobo_robot_collision_model,
    visualize_curobo_world_collision_model,
)
from embodichain.lab.sim.motion.planners.utils import MoveType
from embodichain.utils.math import matrix_from_quat, quat_xyzw_to_wxyz

_SIM_ROBOT_UID = "curobo_franka_inprocess_test"
_SIM_CONTROL_PART = "arm"
_SIM_BLOCK_DIMS = [0.18, 0.40, 0.36]
_SIM_BLOCK_POS = (0.45, 0.0, 0.18)

_NO_MIMIC_URDF = """\
<?xml version="1.0"?>
<robot name="arm">
  <link name="base"/>
  <link name="link1"/>
  <joint name="joint1" type="revolute">
    <parent link="base"/>
    <child link="link1"/>
    <axis xyz="0 0 1"/>
    <limit effort="100" lower="-3.14" upper="3.14" velocity="2.0"/>
  </joint>
</robot>
"""


@pytest.fixture(scope="module", autouse=True)
def _restore_torch_precision_settings():
    """Keep cuRobo's process-wide TF32 changes local to this test module."""
    matmul_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_allow_tf32 = torch.backends.cudnn.allow_tf32
    matmul_precision = torch.get_float32_matmul_precision()

    yield

    torch.backends.cuda.matmul.allow_tf32 = matmul_allow_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_allow_tf32
    torch.set_float32_matmul_precision(matmul_precision)


def _raise_module_not_found(*args, **kwargs):
    raise ModuleNotFoundError("curobo not installed")


def test_public_config_imports_without_curobo():
    """The planner package must export cuRobo configs without curobo installed."""
    assert CuroboPlannerCfg.__name__ == "CuroboPlannerCfg"
    assert CuroboPlannerCfgDirect is CuroboPlannerCfg
    assert CuroboPlannerCfg().planner_type == "curobo"


def test_matrix_to_position_quaternion_uses_wxyz():
    matrix = torch.eye(4).unsqueeze(0)
    xyzw = torch.tensor([[1.0, 2.0, 3.0, 4.0]]) / math.sqrt(30.0)
    matrix[:, :3, :3] = matrix_from_quat(xyzw)
    position, quaternion = _matrix_to_position_quaternion(matrix)
    assert torch.equal(position, torch.zeros(1, 3))
    torch.testing.assert_close(
        quaternion,
        torch.tensor([[4.0, 1.0, 2.0, 3.0]]) / math.sqrt(30.0),
    )
    assert position.is_contiguous()
    assert quaternion.is_contiguous()


def test_matrix_to_position_quaternion_rejects_non_4x4_batch():
    with pytest.raises(ValueError, match="4, 4"):
        _matrix_to_position_quaternion(torch.zeros(3, 3))


def test_missing_curobo_is_actionable(monkeypatch):
    monkeypatch.setattr(importlib, "import_module", _raise_module_not_found)
    with pytest.raises(ImportError, match=r"cu12.*cu13"):
        _require_curobo()


@pytest.mark.no_sim
@pytest.mark.parametrize("precision", ["highest", "high", "medium"])
@pytest.mark.parametrize(
    "failure_module",
    [
        None,
        "curobo.trajectory_timeopt",
        "curobo.motion_planner",
        "curobo.batch_motion_planner",
        "curobo.collision_checking",
        "curobo.types",
        "curobo.scene",
        "curobo._src.runtime",
    ],
)
def test_curobo_import_preserves_caller_precision(
    monkeypatch: pytest.MonkeyPatch, precision: str, failure_module: str | None
) -> None:
    original_precision = torch.get_float32_matmul_precision()
    original_matmul = torch.backends.cuda.matmul.allow_tf32
    original_cudnn = torch.backends.cudnn.allow_tf32
    facade = SimpleNamespace(
        **{
            name: object()
            for name in (
                "MotionPlanner",
                "MotionPlannerCfg",
                "BatchMotionPlanner",
                "RobotCollisionChecker",
                "RobotCollisionCheckerCfg",
                "JointState",
                "Pose",
                "GoalToolPose",
                "DeviceCfg",
                "ToolPoseCriteria",
                "Scene",
            )
        }
    )

    def import_backend(name: str):
        torch.set_float32_matmul_precision(
            "high" if precision == "highest" else "highest"
        )
        torch.backends.cudnn.allow_tf32 = True
        if name == failure_module:
            raise ModuleNotFoundError("cuRobo dependency unavailable")
        return facade

    try:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32 = False
        expected_matmul = torch.backends.cuda.matmul.allow_tf32
        monkeypatch.setattr(importlib, "import_module", import_backend)
        if failure_module is None:
            assert _require_curobo().MotionPlanner is facade.MotionPlanner
        else:
            with pytest.raises(ImportError, match="cuRobo V2"):
                _require_curobo()
        assert torch.get_float32_matmul_precision() == precision
        assert torch.backends.cuda.matmul.allow_tf32 == expected_matmul
        assert torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_matmul
        torch.backends.cudnn.allow_tf32 = original_cudnn
        torch.set_float32_matmul_precision(original_precision)


def test_unknown_dynamic_obstacle_is_rejected():
    with pytest.raises(ValueError, match="unknown obstacle"):
        _validate_dynamic_obstacles({"unknown": torch.eye(4)}, ["known"])


def test_dynamic_obstacle_shape_is_validated():
    # (4, 4) is not batched -> rejected; the API requires (B, 4, 4).
    with pytest.raises(ValueError, match="4, 4"):
        _validate_dynamic_obstacles({"known": torch.eye(4)}, ["known"])


def test_curobo_plan_options_carries_context_fields():
    opts = CuroboPlanOptions(
        start_qpos=torch.zeros(2, 7),
        control_part="arm",
        max_attempts=3,
    )
    assert opts.control_part == "arm"
    assert opts.max_attempts == 3
    assert opts.start_qpos.shape == (2, 7)


def test_curobo_planner_cfg_defaults():
    cfg = CuroboPlannerCfg(robot_uid="franka")
    assert cfg.planner_type == "curobo"
    assert cfg.log_level == "error"
    assert cfg.warmup_iterations == 1
    assert cfg.max_attempts == 5
    assert cfg.position_tolerance == 0.005
    assert cfg.orientation_tolerance == 0.05
    assert cfg.use_runtime_tcp is False
    assert cfg.cuda_device is None
    assert cfg.use_cuda_graph is True
    assert cfg.cuda_graph_fallback is True
    assert cfg.cuda_graph_capture_error_mode == "thread_local"
    assert cfg.capture_acquire_timeout == 2.0
    assert isinstance(cfg.world, CuroboWorldCfg)
    # No external-YAML / profile config; the base-frame override defaults to None.
    assert cfg.sim_base_to_curobo_base is None
    assert not hasattr(cfg, "robot_profiles")
    assert not hasattr(cfg.world, "world_config_path")


@pytest.mark.parametrize(
    ("first", "second", "noted"),
    [
        (False, True, {"box", "pot"}),
        (False, False, set()),
        (True, None, set()),
        ([True, False], None, set()),
    ],
)
def test_obstacle_fallback_notes_only_obstacles_a_successful_plan_left_out(
    monkeypatch, first, second, noted
):
    from embodichain.lab.sim.motion._left_out_obstacles import (
        _collect_left_out_obstacles,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanResult

    planner = object.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(
        world=SimpleNamespace(dynamic_obstacle_names=["box", "can", "pot"])
    )
    outcomes = [first, second]
    planned_without = []

    def plan_carrying(held, targets, start, backends, options, base_inv):
        planned_without.append(options.disabled_obstacles)
        return PlanResult(
            success=torch.as_tensor(outcomes[len(planned_without) - 1]).reshape(-1)
        )

    monkeypatch.setattr(planner, "_plan_carrying", plan_carrying)
    monkeypatch.setattr(planner, "_switch_dynamic_obstacles", lambda *args: None)
    options = CuroboPlanOptions(
        disabled_obstacles=("can",), dynamic_obstacle_fallback=True
    )

    with _collect_left_out_obstacles() as left_out:
        planner._plan_around_dynamic_obstacles(
            None, [], torch.zeros(1, 6), {}, options, None, control_part="arm"
        )

    assert planned_without[0] == ("can",)
    assert len(planned_without) == (1 if first else 2)
    assert left_out == noted
    if first:
        assert options.disabled_obstacles == ("can",)


def test_collision_change_resolution_is_opt_in():
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(robot_uid="robot")
    assert planner.cfg.world_change_at_collision_resolution is False
    assert planner.collision_world_info.change_resolution is None

    planner.cfg.world_change_at_collision_resolution = True
    assert planner.collision_world_info.change_resolution == pytest.approx(0.01)
    planner.cfg.collision_activation_distance = 0.02
    assert planner.collision_world_info.change_resolution == pytest.approx(0.02)


@pytest.mark.parametrize("name", ["position_tolerance", "orientation_tolerance"])
@pytest.mark.parametrize("value", [0.0, -0.01, float("nan"), float("inf"), True])
def test_curobo_rejects_invalid_convergence_tolerance(name, value):
    with pytest.raises(ValueError, match=name):
        CuroboPlannerCfg(**{name: value})


@pytest.mark.parametrize(
    ("batch_size", "max_attempts"),
    [(1, None), (8, 3)],
)
def test_cspace_planning_uses_direct_seed_before_graph_seed(
    monkeypatch, batch_size, max_attempts
):
    """Use the same direct-first c-space policy for scalar and batched plans."""
    calls = []

    class _FakeV2Planner:
        def plan_cspace(self, goal, current, **kwargs):
            del goal, current
            calls.append(kwargs)
            return None

    planner = object.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(
        max_attempts=5,
        max_planning_time=None,
        cuda_graph_capture_error_mode="thread_local",
    )
    planner.device = torch.device("cpu")
    planner._curobo_device = torch.device("cpu")
    planner._bindings = SimpleNamespace(Runtime=SimpleNamespace(cuda_graphs=True))
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(
        planner,
        "_to_curobo_joint_state",
        lambda _qpos, _backend: object(),
    )
    monkeypatch.setattr(
        planner,
        "_to_curobo_joint_goal",
        lambda _qpos, _backend: object(),
    )
    backend = SimpleNamespace(
        planner=_FakeV2Planner(),
        use_cuda_graph=False,
    )
    start = torch.zeros(batch_size, 7)
    target = PlanState.from_qpos(
        torch.full((batch_size, 7), 0.1),
        move_type=MoveType.JOINT_MOVE,
    )

    result = planner._plan_segments(
        [target],
        start,
        {MoveType.JOINT_MOVE: backend},
        CuroboPlanOptions(max_attempts=max_attempts),
    )

    assert result.success.tolist() == [False] * batch_size
    assert calls == [
        {
            "max_attempts": 5 if max_attempts is None else max_attempts,
            "enable_graph_attempt": 1,
        }
    ]


@pytest.mark.parametrize(
    ("batch_size", "max_attempts"),
    [(1, None), (8, 3)],
)
def test_pose_planning_uses_direct_seed_before_graph_seed(
    monkeypatch, batch_size, max_attempts
):
    """Keep scalar and batched pose planning on the same seed schedule."""
    calls = []

    class _FakeV2Planner:
        def plan_pose(self, goal, current, **kwargs):
            del goal, current
            calls.append(kwargs)
            return None

    planner = object.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(
        max_attempts=5,
        max_planning_time=None,
        cuda_graph_capture_error_mode="thread_local",
    )
    planner.device = torch.device("cpu")
    planner._curobo_device = torch.device("cpu")
    planner._bindings = SimpleNamespace(Runtime=SimpleNamespace(cuda_graphs=True))
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(
        planner,
        "_to_curobo_joint_state",
        lambda _qpos, _backend: object(),
    )
    monkeypatch.setattr(
        planner,
        "_to_curobo_pose_goal",
        lambda _xpos, _backend, _base_inv: object(),
    )
    backend = SimpleNamespace(
        planner=_FakeV2Planner(),
        use_cuda_graph=False,
    )
    start = torch.zeros(batch_size, 7)
    target = PlanState.from_xpos(
        torch.eye(4).unsqueeze(0).expand(batch_size, -1, -1).clone(),
        move_type=MoveType.EEF_MOVE,
    )

    result = planner._plan_segments(
        [target],
        start,
        {MoveType.EEF_MOVE: backend},
        CuroboPlanOptions(max_attempts=max_attempts),
    )

    assert result.success.tolist() == [False] * batch_size
    assert calls == [
        {
            "max_attempts": 5 if max_attempts is None else max_attempts,
            "enable_graph_attempt": 1,
        }
    ]


@pytest.mark.parametrize("batch_size", [1, 8])
def test_nearest_pose_goals_apply_to_single_environment_plans(monkeypatch, batch_size):
    """A batched plan with joint targets keeps the default for its pose goals."""
    nearest, poses = [], []
    planner = object.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(
        max_attempts=1,
        max_planning_time=None,
        cuda_graph_capture_error_mode="thread_local",
        pose_goal_configuration="nearest",
    )
    planner.device = planner._curobo_device = torch.device("cpu")
    planner._bindings = SimpleNamespace(Runtime=SimpleNamespace(cuda_graphs=True))
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(planner, "_to_curobo_joint_state", lambda *_: object())
    monkeypatch.setattr(planner, "_to_curobo_pose_goal", lambda *_: object())
    monkeypatch.setattr(
        planner, "_plan_pose_to_nearest_ik", lambda *args: nearest.append(args)
    )
    backend = SimpleNamespace(
        planner=SimpleNamespace(
            plan_pose=lambda *_args, **kwargs: poses.append(kwargs),
            plan_cspace=lambda *_args, **_kwargs: None,
        ),
        use_cuda_graph=False,
    )

    planner._plan_segments(
        [
            PlanState.from_xpos(
                torch.eye(4).expand(batch_size, -1, -1).clone(),
                move_type=MoveType.EEF_MOVE,
            ),
            PlanState.from_qpos(
                torch.zeros(batch_size, 7), move_type=MoveType.JOINT_MOVE
            ),
        ],
        torch.zeros(batch_size, 7),
        {MoveType.EEF_MOVE: backend, MoveType.JOINT_MOVE: backend},
        CuroboPlanOptions(),
    )

    assert len(nearest) == (batch_size == 1)
    assert len(poses) == 1


def test_partial_pose_native_costs_reset_and_unused_targets_are_sanitized(monkeypatch):
    """Mixed Cartesian semantics reach cuRobo without hidden pose completion."""
    criteria_calls, goals = [], []
    planner = object.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(max_attempts=1, max_planning_time=None)
    planner.device = planner._curobo_device = torch.device("cpu")
    planner._bindings = SimpleNamespace(
        ToolPoseCriteria=lambda **values: values,
        DeviceCfg=lambda **values: values,
        Runtime=SimpleNamespace(cuda_graphs=True),
    )
    backend = SimpleNamespace(
        planner=SimpleNamespace(
            update_tool_pose_criteria=lambda values: criteria_calls.append(
                values["tcp"]
            ),
            plan_pose=lambda *_args, **_kwargs: None,
        ),
        tool_frame="tcp",
        profile=SimpleNamespace(tool_frame_to_tcp=None),
        tool_to_frame_matrix=None,
        use_cuda_graph=False,
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(planner, "_to_curobo_joint_state", lambda *_: object())
    monkeypatch.setattr(
        planner, "_to_curobo_pose_goal", lambda pose, *_: goals.append(pose.clone())
    )
    position, orientation, full = (torch.eye(4)[None].clone() for _ in range(3))
    position[:, :3, :3] = torch.nan
    position[:, 0, 3] = 0.4
    orientation[:, :3, 3] = torch.nan
    planner._plan_segments(
        [PlanState.from_xpos(pose) for pose in (position, orientation, full)],
        torch.zeros(1, 7),
        {MoveType.EEF_MOVE: backend},
        CuroboPlanOptions(waypoint_modalities=["position", "orientation", "pose"]),
    )
    assert [item["terminal_pose_axes_weight_factor"] for item in criteria_calls] == [
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1],
        [1] * 6,
    ]
    assert all(
        item["non_terminal_pose_axes_weight_factor"] == [0] * 6
        for item in criteria_calls
    )
    assert all(bool(torch.isfinite(pose).all()) for pose in goals)
    assert float(goals[0][0, 0, 3]) == pytest.approx(0.4)
    torch.testing.assert_close(goals[1][0, :3, 3], torch.zeros(3))


def test_position_only_rejects_translated_tool_origin():
    planner = object.__new__(CuroboPlanner)
    planner._curobo_device = torch.device("cpu")
    transform = torch.eye(4)
    transform[2, 3] = 0.1
    backend = SimpleNamespace(tool_to_frame_matrix=transform)
    with pytest.raises(ValueError, match="coincident tool/TCP"):
        planner._set_pose_modality(backend, "position")


@pytest.mark.parametrize(
    "values",
    [
        {"direction": (0, 0, 0)},
        {"direction": (0, math.nan, 1)},
        {"rotation_axis": (0, 0, 0)},
        {"non_terminal_scale": 0},
    ],
)
def test_linear_motion_factory_rejects_undefined_directions(values):
    with pytest.raises(ValueError):
        CuroboPoseConstraintCfg.linear_motion(**values)


@pytest.mark.parametrize(
    "values",
    [
        {"path_position_projector": [[1, 0], [0, 1]]},
        {"path_rotation_projector": [[1, 1, 0], [0, 1, 0], [0, 0, 0]]},
        {"path_position_projector": [[2, 0, 0], [0, 0, 0], [0, 0, 0]]},
        {"path_position_projector": [[math.nan, 0, 0], [0, 0, 0], [0, 0, 0]]},
        {"frame": "world"},
        {"rotation_scale": 0},
        {"position_tolerance": -0.1},
        {"orientation_tolerance": math.pi + 0.1},
    ],
)
def test_pose_path_constraint_rejects_invalid_projectors_and_bounds(values):
    with pytest.raises(ValueError):
        CuroboPoseConstraintCfg(**values)


def test_pose_path_constraint_rejects_oblique_idempotent_projector():
    with pytest.raises(ValueError, match="symmetric"):
        CuroboPoseConstraintCfg(
            path_rotation_projector=((1, 1, 0), (0, 0, 0), (0, 0, 0))
        )


def test_pose_constraint_factory_returns_serializable_projectors():
    cfg = CuroboPoseConstraintCfg.linear_motion(
        direction=(2, 0, 0), rotation_axis=(0, 0, 3)
    )
    assert cfg.path_position_projector == (
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    assert cfg.path_rotation_projector == (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0),
    )
    # A JSON round trip contains only data, including nested list projectors.
    import json

    restored = CuroboPoseConstraintCfg(**json.loads(json.dumps(cfg.to_dict())))
    assert restored.to_dict() == cfg.to_dict()


def test_robot_profile_embeds_tcp_once_and_keys_calibration(tmp_path, monkeypatch):
    """Different TCP calibrations cannot reuse one generated native tool frame."""
    source = tmp_path / "robot.urdf"
    source.write_text(_NO_MIMIC_URDF)
    offset = torch.eye(4)
    offset[2, 3] = 0.2
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(robot_uid="robot")
    planner.cfg.auto_gen.cache_dir = str(tmp_path / "cache")
    planner._curobo_device = torch.device("cpu")
    planner.robot = SimpleNamespace(
        cfg=SimpleNamespace(fpath=str(source)),
        _solvers={
            "arm": SimpleNamespace(
                end_link_name="link1", root_link_name="base", tcp_xpos=offset
            )
        },
    )
    monkeypatch.setattr(planner, "_resolve_sim_joint_names", lambda _: ["joint1"])
    monkeypatch.setattr(
        "embodichain.lab.sim.motion.planners.curobo.curobo_planner._curobo_joint_limits",
        lambda *args, **kwargs: {"max_velocity": [1.0], "max_acceleration": [15.0]},
    )

    def generate(robot, control_part, output_path, **kwargs):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump({"robot_cfg": {"kinematics": {"base_link": "base"}}})
        )
        path.with_suffix(".motion.urdf").write_text(_NO_MIMIC_URDF)
        return output_path

    exporter = Mock(side_effect=generate)
    monkeypatch.setattr(curobo_yaml, "generate_curobo_robot_yaml", exporter)
    first = planner._materialize_profile("arm")
    repeated = planner._materialize_profile("arm")
    assert exporter.call_count == 1
    assert first.robot_config_path == repeated.robot_config_path
    assert first.tool_frame_name == "embodichain_tcp"
    assert first.tool_frame_to_tcp is None
    assert exporter.call_args.kwargs["tool_frame_to_tcp"] == offset.tolist()
    backend = SimpleNamespace(profile=first, tool_to_frame_matrix=None)
    goal = torch.eye(4)[None]
    torch.testing.assert_close(planner._tcp_to_tool_pose(goal, backend), goal)
    offset[2, 3] = 0.3
    changed = planner._materialize_profile("arm")
    assert exporter.call_count == 2
    assert changed.robot_config_path != first.robot_config_path


def test_pose_path_constraints_require_matching_full_pose_native_segments():
    planner = object.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(preserve_plan_samples=True)
    pose = PlanState.from_xpos(torch.eye(4)[None])
    constraint = CuroboPoseConstraintCfg.linear_motion()
    options = CuroboPlanOptions(path_constraints=[None, constraint])
    with pytest.raises(ValueError, match="target count"):
        planner._validate_path_constraints([pose], options)
    options.path_constraints = [constraint]
    with pytest.raises(ValueError, match="full-pose"):
        planner._validate_path_constraints(
            [PlanState.from_qpos(torch.zeros(1, 7))], options
        )
    options.waypoint_modalities = ["position"]
    with pytest.raises(ValueError, match="full-pose"):
        planner._validate_path_constraints([pose], options)
    options.waypoint_modalities = None
    planner.cfg.preserve_plan_samples = False
    with pytest.raises(ValueError, match="preserve_plan_samples"):
        planner._validate_path_constraints([pose], options)


def _pose_test_bindings():
    """Use plain native-criteria stand-ins; no optional cuRobo import or GPU."""
    return SimpleNamespace(
        ToolPoseCriteria=lambda **values: SimpleNamespace(values=values),
        DeviceCfg=lambda **values: values,
    )


@pytest.mark.parametrize("raise_inside", [False, True])
def test_pose_path_cost_is_scoped_and_transforms_both_tcp_projectors(raise_inside):
    active = {}
    planner = object.__new__(CuroboPlanner)
    planner._curobo_device = torch.device("cpu")
    planner._bindings = _pose_test_bindings()
    tool_to_tcp = torch.eye(4)
    # A 45-degree tool/TCP calibration exposes the sign of off-diagonal terms.
    c = math.sqrt(0.5)
    tool_to_tcp[:3, :3] = torch.tensor([[c, -c, 0.0], [c, c, 0.0], [0.0, 0.0, 1.0]])
    tool_to_tcp[2, 3] = 0.1
    backend = SimpleNamespace(
        tool_frame="tool",
        profile=SimpleNamespace(tool_frame_to_tcp=tool_to_tcp.tolist()),
        planner=SimpleNamespace(update_tool_pose_criteria=active.update),
    )
    constraint = CuroboPoseConstraintCfg.linear_motion(
        direction=(2, 0, 0), rotation_axis=(2, 0, 0)
    )
    try:
        with planner._pose_constraint_scope(backend, constraint):
            expected = torch.tensor(
                [[0.5, -0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]
            )
            for name in ("path_position_projector", "path_rotation_projector"):
                torch.testing.assert_close(active["tool"].values[name], expected)
            assert active["tool"].values["enforce_path_tolerance"]
            if raise_inside:
                raise RuntimeError("native planning failed")
    except RuntimeError:
        assert raise_inside
    assert active["tool"].values["non_terminal_pose_axes_weight_factor"] == [0.0] * 6
    constraint.position_scale = 2.0
    constraint.rotation_scale = 3.0
    constraint.position_tolerance = 0.01
    with planner._pose_constraint_scope(backend, constraint):
        assert active["tool"].values["path_position_axis_scale"] == [2.0] * 3
        assert active["tool"].values["path_rotation_axis_scale"] == [3.0] * 3
        assert active["tool"].values["path_tolerance"] == pytest.approx(
            [0.01 * 2.0, 2.0 * math.sin(0.05 / 2.0) * 3.0]
        )


@pytest.mark.parametrize(
    ("mode", "angle", "tolerance"),
    [
        ("line_position", 0.2, 0.05),
        ("line_rotation", 0.2, 0.05),
        ("line_rotation", 1e-4, 1e-5),
        ("plane", 0.6, 0.05),
        ("orientation_only", 0.2, 0.05),
        ("free_yaw", 0.6, 0.05),
        ("free_yaw", math.pi, 0.05),
        ("distinct_goals", 0.6, 0.05),
    ],
)
def test_pose_path_validation_checks_selected_tcp_components(
    monkeypatch, mode, angle, tolerance
):
    planner = object.__new__(CuroboPlanner)
    planner._curobo_device = torch.device("cpu")
    planner._bindings = _pose_test_bindings()
    tool_to_tcp = torch.eye(4)
    tool_to_tcp[2, 3] = 0.1
    tcp = torch.eye(4).expand(2, 3, -1, -1).clone()
    tcp[:, :, 0, 3] = torch.tensor([0.0, 0.05, 0.1])
    goal = torch.eye(4).expand(2, -1, -1).clone()
    goal[:, 0, 3] = 0.1
    cfg = CuroboPoseConstraintCfg.linear_motion(
        direction=(1, 0, 0), orientation_tolerance=tolerance
    )
    expected = [True, False]
    yaw = torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    if mode == "line_position":
        tcp[1, 1, 1, 3] = 0.02
    elif mode == "plane":
        cfg = CuroboPoseConstraintCfg(
            path_position_projector=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        )
        tcp[:, :, :3, :3] = yaw
        tcp[1, 1, 2, 3] = 0.02
    elif mode == "orientation_only":
        cfg = CuroboPoseConstraintCfg(
            path_rotation_projector=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        )
        tcp[:, :, 1, 3] = 0.4  # Position is intentionally unconstrained.
        tcp[1, 1, :3, :3] = yaw
    elif mode == "free_yaw":
        cfg = CuroboPoseConstraintCfg.linear_motion(
            direction=(1, 0, 0), rotation_axis=(0, 0, 1)
        )
        # Small tilt combined with arbitrary free yaw must retain the same
        # acceptance bound, including near pi where the SO(3) log mixes them.
        for row, tilt in enumerate((0.9 * tolerance, 1.1 * tolerance)):
            roll = torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, math.cos(tilt), -math.sin(tilt)],
                    [0.0, math.sin(tilt), math.cos(tilt)],
                ]
            )
            tcp[row, 1, :3, :3] = yaw @ roll
    elif mode == "distinct_goals":
        other_frame = torch.eye(4)
        other_frame[:3, :3] = yaw
        other_frame[:3, 3] = torch.tensor([0.2, 0.4, 0.1])
        tcp[1] = other_frame @ tcp[1]
        goal[1] = other_frame @ goal[1]
        expected = [True, True]
    else:
        tcp[1, 1, :3, :3] = yaw
    tools = tcp @ torch.linalg.inv(tool_to_tcp)
    backend = SimpleNamespace(
        tool_frame="tool",
        profile=SimpleNamespace(tool_frame_to_tcp=tool_to_tcp.tolist()),
        planner=SimpleNamespace(
            compute_kinematics=lambda _: SimpleNamespace(
                tool_poses=SimpleNamespace(
                    get_link_pose=lambda _: SimpleNamespace(
                        get_matrix=lambda: tools.reshape(-1, 4, 4)
                    )
                )
            )
        ),
    )
    monkeypatch.setattr(planner, "_to_curobo_joint_state", lambda *args: object())
    monkeypatch.setattr(
        planner, "_sim_world_to_curobo_base_pose", lambda pose, *_: pose
    )
    valid = planner._pose_path_validity(torch.zeros(2, 3, 7), goal, backend, cfg, None)
    assert valid.tolist() == expected


def test_pose_path_postcheck_rejects_native_success_per_environment(monkeypatch):
    """A successful native solve still fails rows whose calibrated TCP drifts."""
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(robot_uid="robot", preserve_plan_samples=True)
    planner.device = planner._curobo_device = torch.device("cpu")
    planner._bindings = _pose_test_bindings()
    planner._bindings.Runtime = SimpleNamespace(cuda_graphs=False)
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(planner, "_to_curobo_joint_state", lambda joints, _: joints)
    monkeypatch.setattr(planner, "_to_curobo_pose_goal", lambda *args: object())
    monkeypatch.setattr(
        planner, "_sim_world_to_curobo_base_pose", lambda pose, *_: pose
    )
    start = torch.zeros(2, 7)
    start[1] = 0.2
    positions = start[:, None, :].repeat(1, 3, 1)
    positions[:, :, 0] += torch.tensor([0.0, 0.1, 0.2])
    native_success = torch.ones(2, dtype=torch.bool)
    monkeypatch.setattr(
        planner,
        "_extract_segment",
        lambda *_: (
            native_success.clone(),
            positions.clone(),
            torch.full((2, 3), 0.1),
            None,
            None,
        ),
    )
    offset = torch.eye(4)
    offset[2, 3] = 0.2
    goal = torch.eye(4).repeat(2, 1, 1)
    goal[:, 2, 3] = 0.2
    tools = torch.eye(4).repeat(2, 3, 1, 1)
    # The native tool origin stays exactly on the line for both rows. Only
    # row one's tilted long TCP leaves the tube, despite native success.
    tilt = 0.045
    tools[1, 1, :3, :3] = torch.tensor(
        [
            [math.cos(tilt), 0.0, math.sin(tilt)],
            [0.0, 1.0, 0.0],
            [-math.sin(tilt), 0.0, math.cos(tilt)],
        ]
    )
    backend = SimpleNamespace(
        tool_frame="tool",
        profile=SimpleNamespace(tool_frame_to_tcp=offset.tolist()),
        use_cuda_graph=False,
        planner=SimpleNamespace(
            plan_pose=lambda *args, **kwargs: object(),
            update_tool_pose_criteria=lambda values: None,
            compute_kinematics=lambda _: SimpleNamespace(
                tool_poses=SimpleNamespace(
                    get_link_pose=lambda _: SimpleNamespace(
                        get_matrix=lambda: tools.reshape(-1, 4, 4)
                    )
                )
            ),
        ),
    )
    result = planner._plan_segments(
        [PlanState.from_xpos(goal)],
        start,
        {MoveType.EEF_MOVE: backend},
        CuroboPlanOptions(path_constraints=[CuroboPoseConstraintCfg.linear_motion()]),
    )
    assert native_success.tolist() == [True, True]
    assert result.success.tolist() == [True, False]
    torch.testing.assert_close(result.positions[0], positions[0])
    torch.testing.assert_close(
        result.positions[1], start[1].expand_as(result.positions[1])
    )


@pytest.mark.parametrize("component", ["position", "rotation"])
def test_pose_projection_uses_configured_error_frame(monkeypatch, component):
    planner = object.__new__(CuroboPlanner)
    planner._curobo_device = torch.device("cpu")
    planner._bindings = _pose_test_bindings()
    goal = torch.eye(4)[None]
    c = math.sqrt(0.5)
    goal[0, :3, :3] = torch.tensor([[c, -c, 0.0], [c, c, 0.0], [0.0, 0.0, 1.0]])
    tcp = goal[:, None].clone()
    x_projector = ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    if component == "position":
        tcp[0, 0, :3, 3] = torch.tensor([c, -c, 0.0]) * 0.02
        values = {"path_position_projector": x_projector}
    else:
        a = 0.2
        base_roll = matrix_from_quat(
            torch.tensor(
                [c * math.sin(a / 2), -c * math.sin(a / 2), 0.0, math.cos(a / 2)]
            )
        )
        tcp[0, 0, :3, :3] = base_roll @ goal[0, :3, :3]
        values = {"path_rotation_projector": x_projector}
    backend = SimpleNamespace(
        tool_frame="tool",
        profile=SimpleNamespace(tool_frame_to_tcp=None),
        planner=SimpleNamespace(
            compute_kinematics=lambda _: SimpleNamespace(
                tool_poses=SimpleNamespace(
                    get_link_pose=lambda _: SimpleNamespace(
                        get_matrix=lambda: tcp.reshape(-1, 4, 4)
                    )
                )
            )
        ),
    )
    monkeypatch.setattr(planner, "_to_curobo_joint_state", lambda *args: object())
    monkeypatch.setattr(
        planner, "_sim_world_to_curobo_base_pose", lambda pose, *_: pose
    )
    for frame, expected in (("goal", True), ("base", False)):
        cfg = CuroboPoseConstraintCfg(frame=frame, **values)
        assert planner._pose_path_validity(
            torch.zeros(1, 1, 7), goal, backend, cfg, None
        ).tolist() == [expected]


def test_extract_segment_uses_curobo_exclusive_last_tstep(monkeypatch):
    """Do not admit cuRobo padding beyond each trajectory's slice end."""
    planner = object.__new__(CuroboPlanner)
    planner._curobo_device = torch.device("cpu")
    planner.cfg = SimpleNamespace(interpolation_dt=0.025)
    monkeypatch.setattr(
        planner,
        "_map_curobo_to_sim",
        lambda positions, _joint_names, _backend: positions,
    )

    positions = torch.tensor(
        [
            [[0.0], [1.0], [2.0], [math.nan], [math.nan], [math.nan]],
            [[10.0], [11.0], [12.0], [13.0], [14.0], [math.nan]],
        ]
    )
    result = SimpleNamespace(
        success=torch.tensor([[True], [True]]),
        interpolated_last_tstep=torch.tensor([[3], [5]]),
        interpolated_trajectory=SimpleNamespace(
            position=positions,
            dt=torch.tensor([[0.1], [0.2]]),
            joint_names=["joint"],
        ),
    )

    success, extracted, dt, velocities, accelerations = planner._extract_segment(
        result, SimpleNamespace()
    )

    assert success.tolist() == [True, True]
    assert extracted.shape == (2, 5, 1)
    assert torch.isfinite(extracted).all()
    assert extracted[0, :, 0].tolist() == [0.0, 1.0, 2.0, 2.0, 2.0]
    assert extracted[1, :, 0].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0]
    assert dt[0].tolist() == pytest.approx([0.0, 0.1, 0.1, 0.0, 0.0])
    assert dt[1].tolist() == pytest.approx([0.0, 0.2, 0.2, 0.2, 0.2])
    assert velocities is None
    assert accelerations is None


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("debug", logging.DEBUG),
        ("INFO", logging.INFO),
        ("warn", logging.WARNING),
        ("warning", logging.WARNING),
        ("error", logging.ERROR),
    ],
)
def test_configure_curobo_logging_sets_package_logger(
    monkeypatch, configured, expected
):
    configured_levels = []
    curobo_logger = logging.getLogger("curobo")
    monkeypatch.setattr(curobo_logger, "setLevel", configured_levels.append)

    _configure_curobo_logging(configured)

    assert configured_levels == [expected]


def test_configure_curobo_logging_rejects_unknown_level():
    with pytest.raises(ValueError, match="CuroboPlannerCfg.log_level"):
        _configure_curobo_logging("silent")


def test_curobo_world_cfg_defaults_to_auto_collision_policy():
    cfg = CuroboWorldCfg()

    assert cfg.representation == "auto"
    assert cfg.overrides == {}
    assert cfg.voxel_size == pytest.approx(0.01)
    assert cfg.voxel_padding == pytest.approx(0.005)


def test_curobo_world_cfg_accepts_registered_dynamic_obstacle():
    obstacle = type("NamedObstacle", (), {"uid": "known"})()

    cfg = CuroboWorldCfg(
        rigid_objects=[obstacle],
        dynamic_obstacle_names=["known"],
    )

    assert cfg.dynamic_obstacle_names == ["known"]


def test_curobo_world_cfg_mapping_uses_registry_id_for_dynamic_obstacle():
    obstacle = type("NamedObstacle", (), {"uid": "legacy_uid"})()

    cfg = CuroboWorldCfg(
        rigid_objects={"registry_cube": obstacle},
        dynamic_obstacle_names=["registry_cube"],
    )

    assert cfg.dynamic_obstacle_names == ["registry_cube"]
    assert cfg.rigid_objects["registry_cube"] is obstacle


def test_curobo_world_cfg_mapping_does_not_accept_object_uid_as_alias():
    obstacle = type("NamedObstacle", (), {"uid": "legacy_uid"})()

    with pytest.raises(ValueError, match="not present in rigid_objects"):
        CuroboWorldCfg(
            rigid_objects={"registry_cube": obstacle},
            dynamic_obstacle_names=["legacy_uid"],
        )


def test_curobo_world_cfg_rejects_unregistered_dynamic_obstacle():
    obstacle = type("NamedObstacle", (), {"uid": "known"})()

    with pytest.raises(ValueError, match="not present in rigid_objects"):
        CuroboWorldCfg(
            rigid_objects=[obstacle],
            dynamic_obstacle_names=["unknown"],
        )


def test_curobo_world_cfg_rejects_duplicate_dynamic_obstacle_names():
    obstacle = type("NamedObstacle", (), {"uid": "known"})()

    with pytest.raises(ValueError, match="unique non-empty"):
        CuroboWorldCfg(
            rigid_objects=[obstacle],
            dynamic_obstacle_names=["known", "known"],
        )


def test_curobo_world_cfg_rejects_outer_whitespace_in_obstacle_ids():
    obstacle = type("NamedObstacle", (), {"uid": "known"})()

    with pytest.raises(ValueError, match="without outer whitespace"):
        CuroboWorldCfg(
            rigid_objects={"registry_cube": obstacle},
            dynamic_obstacle_names=[" registry_cube"],
        )
    with pytest.raises(ValueError, match="without outer whitespace"):
        CuroboWorldCfg(rigid_objects={" registry_cube": obstacle})


def test_curobo_world_cfg_rejects_string_dynamic_obstacle_collection():
    obstacle = type("NamedObstacle", (), {"uid": "known"})()

    with pytest.raises(TypeError, match="not a string"):
        CuroboWorldCfg(
            rigid_objects={"registry_cube": obstacle},
            dynamic_obstacle_names="registry_cube",  # type: ignore[arg-type]
        )


def test_curobo_world_cfg_rejects_duplicate_rigid_object_names():
    obstacle_type = type("NamedObstacle", (), {"uid": "duplicate"})

    with pytest.raises(ValueError, match="unique obstacle names"):
        CuroboWorldCfg(rigid_objects=[obstacle_type(), obstacle_type()])


@pytest.mark.parametrize(
    ("multi_env", "expected_mode"),
    [(False, "shared"), (True, "per_env")],
)
def test_curobo_planner_exposes_collision_world_contract(multi_env, expected_mode):
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(
        robot_uid="robot",
        world=CuroboWorldCfg(
            rigid_objects={"registry_cube": object()},
            dynamic_obstacle_names=["registry_cube"],
            multi_env=multi_env,
        ),
    )

    info = planner.collision_world_info

    assert info.dynamic_entity_ids == ("registry_cube",)
    assert info.entity_ids == ("registry_cube",)
    assert info.batch_mode == expected_mode
    assert info.supports_updates is True


def test_curobo_collision_world_binding_merges_owned_obstacle_poses():
    planner = object.__new__(CuroboPlanner)
    configured_pose = torch.eye(4).unsqueeze(0)
    observed_pose = torch.eye(4).unsqueeze(0)
    observed_pose[:, 0, 3] = 0.5
    options = CuroboPlanOptions(dynamic_obstacle_poses={"configured": configured_pose})

    bound = planner.with_collision_world(
        options,
        obstacle_poses={"observed": observed_pose},
    )

    assert bound is options
    assert set(bound.dynamic_obstacle_poses) == {"configured", "observed"}
    assert torch.equal(bound.dynamic_obstacle_poses["observed"], observed_pose)
    assert bound.dynamic_obstacle_poses["observed"] is not observed_pose


def test_auto_gen_defaults_keep_sphere_count_low_and_fit_type_fixed():
    """MorphIt is fixed by the generator while density remains configurable."""
    auto = CuroboPlannerCfg(robot_uid="franka").auto_gen
    assert auto.sphere_density == 0.1
    assert not hasattr(auto, "fit_type")


def test_curobo_planner_class_is_lazy_import_safe():
    """Referencing the class must not import curobo."""
    import sys

    sys.modules.pop("curobo", None)
    assert CuroboPlanner.__name__ == "CuroboPlanner"
    assert "curobo" not in sys.modules


@pytest.mark.parametrize(
    (
        "batch_size",
        "algorithm",
        "enable_timeopt",
        "use_graph",
        "effective_algorithm",
        "expected_lanes",
        "tolerances",
    ),
    [
        (1, "rrt", True, True, "rrt", 8, {}),
        (2, "prm", False, False, "prm", None, {}),
        (17, "rrt", False, True, "rrt", 256, {}),
        (
            1,
            "rrt",
            True,
            False,
            "rrt",
            8,
            {
                "position_tolerance": 0.01,
                "orientation_tolerance": 0.09995833854135666,
                "use_runtime_tcp": True,
            },
        ),
    ],
)
def test_backend_forwards_fast_settings_and_disables_self_collision(
    monkeypatch,
    batch_size,
    algorithm,
    enable_timeopt,
    use_graph,
    effective_algorithm,
    expected_lanes,
    tolerances,
):
    create_kwargs = {}
    cost_manager = SimpleNamespace(disable_self_collision=Mock())
    graph_rollout = SimpleNamespace(get_cost_manager_configs=lambda: [cost_manager])

    class FakeMotionPlannerCfg:
        @staticmethod
        def create(**kwargs):
            create_kwargs.update(kwargs)
            assert runtime.cuda_graphs is use_graph
            return SimpleNamespace(
                trajopt_solver_config=SimpleNamespace(
                    interpolation_dt=None,
                    num_seeds=8,
                    robot_config=SimpleNamespace(
                        dynamics=SimpleNamespace(gravity=None)
                    ),
                ),
                **{
                    f"{effective_algorithm}_graph_planner_config": SimpleNamespace(
                        resources_config=SimpleNamespace(rollout_config=graph_rollout),
                        planner_config=SimpleNamespace(max_batched_lanes=128),
                    )
                },
            )

    class FakeMotionPlanner:
        joint_names = ["joint"]

        def __init__(self, cfg):
            self.cfg = cfg

    planner = CuroboPlanner.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(
        robot_uid="robot",
        graph_planner_algorithm=algorithm,
        enable_timeopt=enable_timeopt,
        interpolation_dt=0.01,
        **tolerances,
    )
    planner._curobo_device = torch.device("cuda:0")
    planner._timeopt_gravity = lambda backend: (0.0, 0.0, 0.0)
    runtime = SimpleNamespace(cuda_graphs=True)
    planner._bindings = SimpleNamespace(
        Runtime=runtime,
        MotionPlannerCfg=FakeMotionPlannerCfg,
        DeviceCfg=lambda device: device,
        MotionPlanner=FakeMotionPlanner,
        BatchMotionPlanner=FakeMotionPlanner,
    )
    planner._validate_profile_joint_names = lambda *args: None
    planner._validate_base_link_name = lambda *args: None
    planner._resolve_tool_frame = lambda profile, _planner: profile.tool_frame_name
    planner._load_runtime_robot_config = lambda path: {
        "robot_cfg": {
            "kinematics": {
                "source": path,
                "tool_frames": ["tool"],
                "self_collision_buffer": {},
                "self_collision_ignore": {},
            }
        }
    }
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    backend = planner._build_backend(
        control_part="arm",
        batch_size=batch_size,
        profile=_CuroboProfile(
            robot_config_path="robot.yml",
            sim_to_curobo_joint_names={"joint": "joint"},
            tool_frame_name="tool",
            tool_frame_to_tcp=[
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.2],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ),
        sim_joint_names=["joint"],
        scene_model=None,
        use_cuda_graph=use_graph,
        planning_mode=MoveType.EEF_MOVE,
    )

    assert create_kwargs["self_collision_check"] is False
    assert create_kwargs["max_batch_size"] == batch_size
    assert create_kwargs["graph_planner_algorithm"] == effective_algorithm
    assert backend.graph_planner_algorithm == effective_algorithm
    assert create_kwargs["use_cuda_graph"] is use_graph
    assert runtime.cuda_graphs is True
    assert create_kwargs["enable_timeopt"] is enable_timeopt
    assert create_kwargs["interpolation_dt"] == 0.01
    assert create_kwargs["position_tolerance"] == tolerances.get(
        "position_tolerance", 0.005
    )
    assert create_kwargs["orientation_tolerance"] == tolerances.get(
        "orientation_tolerance", 0.05
    )
    cost_manager.disable_self_collision.assert_called_once()
    if enable_timeopt:
        assert create_kwargs["robot"]["robot_cfg"]["load_dynamics"] is True
        assert (
            backend.planner.cfg.trajopt_solver_config.robot_config.dynamics.gravity
            == [0.0, 0.0, 0.0]
        )
    if expected_lanes is not None:
        assert (
            backend.planner.cfg.rrt_graph_planner_config.planner_config.max_batched_lanes
            == expected_lanes
        )
    native_kinematics = create_kwargs["robot"]["robot_cfg"]["kinematics"]
    if tolerances.get("use_runtime_tcp", False):
        frame = "__embodichain_tcp_tool"
        extra = native_kinematics.pop("extra_links")[frame]
        assert extra["fixed_transform"] == pytest.approx(
            [0.0, 0.0, 0.2, 2**-0.5, 0.0, 0.0, 2**-0.5]
        )
        assert extra["parent_link_name"] == "tool"
        assert extra["joint_type"] == "FIXED"
        assert extra["link_mass"] == 0.0 and extra["link_inertia"] == [0.0] * 6
        assert backend.tool_frame == frame
        assert backend.profile.tool_frame_to_tcp is None
        goal = torch.eye(4)[None]
        goal[:, 0, 3] = 0.5
        # Native goals now refer to the TCP itself; do not apply its offset twice.
        torch.testing.assert_close(planner._tcp_to_tool_pose(goal, backend), goal)
    else:
        frame = "tool"
        assert backend.profile.tool_frame_to_tcp is not None
    assert native_kinematics == {
        "source": "robot.yml",
        "tool_frames": [frame],
        "self_collision_buffer": {},
        "self_collision_ignore": {},
    }


def _self_collision_planner(monkeypatch, create_kwargs, cost_manager):
    """Planner whose fake cuRobo records factory arguments."""
    rollout = SimpleNamespace(get_cost_manager_configs=lambda: [cost_manager])

    class FakeMotionPlannerCfg:
        @staticmethod
        def create(**kwargs):
            create_kwargs.update(kwargs)
            return SimpleNamespace(
                trajopt_solver_config=SimpleNamespace(num_seeds=8),
                rrt_graph_planner_config=SimpleNamespace(
                    resources_config=SimpleNamespace(rollout_config=rollout),
                    planner_config=SimpleNamespace(max_batched_lanes=128),
                ),
            )

    class FakeMotionPlanner:
        joint_names = ["joint"]

        def __init__(self, cfg):
            self.cfg = cfg

    planner = CuroboPlanner.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(
        robot_uid="robot", self_collision=True, enable_timeopt=False
    )
    planner._curobo_device = torch.device("cuda:0")
    planner._bindings = SimpleNamespace(
        Runtime=SimpleNamespace(cuda_graphs=True),
        MotionPlannerCfg=FakeMotionPlannerCfg,
        DeviceCfg=lambda device: device,
        MotionPlanner=FakeMotionPlanner,
        BatchMotionPlanner=FakeMotionPlanner,
    )
    planner._validate_profile_joint_names = lambda *args: None
    planner._validate_base_link_name = lambda *args: None
    planner._resolve_tool_frame = lambda *args: "tool"
    planner._load_runtime_robot_config = lambda path: {
        "robot_cfg": {
            "kinematics": {
                "lock_joints": {"other": 0.0},
                "self_collision_buffer": {},
                "self_collision_ignore": {},
            }
        }
    }
    planner._self_collision_ignore = lambda path: {"link_a": ["link_b"]}
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    return planner


def test_self_collision_checks_with_passive_joints_locked_where_observed(monkeypatch):
    create_kwargs = {}
    cost_manager = SimpleNamespace(disable_self_collision=Mock())
    planner = _self_collision_planner(monkeypatch, create_kwargs, cost_manager)
    planner.robot = SimpleNamespace(
        joint_names=["joint", "other"],
        control_parts={"arm": ["joint"]},
        get_qpos=lambda: torch.tensor([[0.1, 0.7]]),
    )

    backend = planner._build_backend(
        control_part="arm",
        batch_size=1,
        profile=_CuroboProfile(
            robot_config_path="robot.yml",
            sim_to_curobo_joint_names={"joint": "joint"},
        ),
        sim_joint_names=["joint"],
        scene_model=None,
        use_cuda_graph=False,
        planning_mode=MoveType.EEF_MOVE,
        passive_locks=planner._observed_passive_locks("arm"),
    )

    assert create_kwargs["self_collision_check"] is True
    cost_manager.disable_self_collision.assert_not_called()
    kinematics = create_kwargs["robot"]["robot_cfg"]["kinematics"]
    # The other arm is locked where it is observed, not at its initial value.
    assert kinematics["lock_joints"] == {"other": pytest.approx(0.7)}
    assert kinematics["self_collision_ignore"] == {"link_a": ["link_b"]}
    assert backend.passive_locks == {"other": pytest.approx(0.7)}
    # Finger-sized motion keeps the backend; a moved arm joint rebuilds it.
    assert planner._passive_locks_match(
        backend.passive_locks, {"joint": 3.0, "other": 0.72}
    )
    assert not planner._passive_locks_match(
        backend.passive_locks, {"joint": 0.1, "other": 0.8}
    )


def test_self_collision_rejects_rows_with_different_passive_joints(monkeypatch):
    planner = _self_collision_planner(monkeypatch, {}, SimpleNamespace())
    planner.robot = SimpleNamespace(
        joint_names=["joint", "other"],
        control_parts={"arm": ["joint"]},
        get_qpos=lambda: torch.tensor([[0.1, 0.7], [0.1, 0.9]]),
    )

    with pytest.raises(ValueError, match="self_collision_lock_tolerance"):
        planner._observed_passive_locks("arm")


def test_self_collision_accepts_rows_that_differ_only_in_planned_joints(monkeypatch):
    planner = _self_collision_planner(monkeypatch, {}, SimpleNamespace())
    planner.robot = SimpleNamespace(
        joint_names=["joint", "other"],
        control_parts={"arm": ["joint"]},
        get_qpos=lambda: torch.tensor([[0.1, 0.7], [0.9, 0.7]]),
    )

    # Each row plans the arm from its own start; only the locked joint agrees.
    assert planner._observed_passive_locks("arm") == {
        "joint": pytest.approx(0.1),
        "other": pytest.approx(0.7),
    }


def test_self_collision_ignore_keeps_sampled_pairs_checked(monkeypatch):
    from embodichain.lab.sim.motion.planners.curobo import curobo_planner

    calls = []

    class FakeBuilder:
        @classmethod
        def from_config(cls, path, device_cfg):
            calls.append(("from_config", path))
            return cls()

        def compute_collision_matrix(self, prune_collisions):
            calls.append(("prune", prune_collisions))
            return {"link_b": ["link_c", "link_a"]}

    monkeypatch.setattr(
        curobo_planner.importlib,
        "import_module",
        lambda name: SimpleNamespace(RobotBuilder=FakeBuilder),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    planner = CuroboPlanner.__new__(CuroboPlanner)
    planner._curobo_device = torch.device("cuda:0")
    planner._bindings = SimpleNamespace(DeviceCfg=lambda device: device)

    first = planner._self_collision_ignore("robot.yml")
    first["link_b"].append("mutated")
    second = planner._self_collision_ignore("robot.yml")

    # Computed once per robot YAML, without pruning never-colliding pairs.
    assert calls == [("from_config", "robot.yml"), ("prune", False)]
    assert second == {"link_b": ["link_a", "link_c"]}


def test_multi_env_scene_model_clones_scene_dictionaries_independently():
    planner = object.__new__(CuroboPlanner)
    scene_model = {
        "voxel": {
            "block": {
                "feature_tensor": torch.ones((2, 2, 2), dtype=torch.float16),
            }
        }
    }

    copies = planner._materialize_multi_env_scene_model(scene_model, batch_size=2)

    assert all(isinstance(scene, dict) for scene in copies)
    assert copies[0] is not copies[1]
    copies[0]["voxel"]["block"]["feature_tensor"].zero_()
    assert torch.all(copies[1]["voxel"]["block"]["feature_tensor"] == 1.0)


@pytest.mark.parametrize(
    ("world_gravity", "tilted", "observed", "expected"),
    [
        ([0, 0, -9.81], False, False, [0, 0, -9.81]),
        ([0, 0, 0], True, False, [0, 0, 0]),
        ([0, 0, -9.81], True, False, [9.81, 0, 0]),
        ([0, 0, -9.81], True, True, [9.81, 0, 0]),
    ],
)
def test_timeopt_gravity_uses_physics_and_the_planning_frame(
    monkeypatch, world_gravity, tilted, observed, expected
):
    from embodichain.lab.sim import SimulationManager

    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(robot_uid="robot", sim_instance_id=3)
    planner._curobo_device = torch.device("cpu")
    world_to_base = torch.eye(4)[None]
    if tilted:
        # Inverse of a +90 degree world rotation about Y.
        world_to_base[0, :3, :3] = torch.tensor(
            [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
        )
    pose = torch.linalg.inv(world_to_base)
    planner.robot = SimpleNamespace(get_link_pose=Mock(return_value=pose))
    if observed:
        planner._query_snapshot = SimpleNamespace(
            full_qpos=torch.zeros(1, 1),
            world_to_base=world_to_base,
        )
        planner.robot.get_link_pose.side_effect = AssertionError("live pose reread")
    manager = SimpleNamespace(
        sim_config=SimpleNamespace(physics_cfg=SimpleNamespace(gravity=world_gravity))
    )
    getter = Mock(return_value=manager)
    monkeypatch.setattr(SimulationManager, "get_instance", getter)
    backend = _CuroboBackend(
        planner=None,
        control_part="arm",
        sim_joint_names=["joint"],
        tool_frame="tool",
        profile=_CuroboProfile(
            "robot.yml", {"joint": "joint"}, sim_base_link_name="base"
        ),
        batch_size=1,
        use_cuda_graph=False,
        planning_mode=MoveType.JOINT_MOVE,
    )
    assert planner._timeopt_gravity(backend) == pytest.approx(expected)
    getter.assert_called_once_with(3)

    # A single native solver cannot use contradictory per-row gravity.
    if tilted:
        planner._query_snapshot = SimpleNamespace(
            full_qpos=torch.zeros(2, 1),
            world_to_base=torch.cat([world_to_base, torch.eye(4)[None]]),
        )
        backend.batch_size = 2
        if world_gravity == [0, 0, 0]:
            assert planner._timeopt_gravity(backend) == (0.0, 0.0, 0.0)
        else:
            with pytest.raises(ValueError, match="entire batch"):
                planner._timeopt_gravity(backend)


@pytest.mark.parametrize(("batch_size", "seeds", "lanes"), [(1, 4, 4), (8, 2, 16)])
def test_warmup_covers_rrt_seed_lanes_and_graph_seed_fitting(
    monkeypatch, batch_size, seeds, lanes
):
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(robot_uid="robot")
    planner._curobo_device = torch.device("cpu")
    planner._synchronize_device = Mock()
    planner._bindings = SimpleNamespace(
        Runtime=SimpleNamespace(cuda_graphs=True),
        JointState=SimpleNamespace(
            from_position=lambda position, **kwargs: SimpleNamespace(
                position=position,
                clone=lambda: SimpleNamespace(position=position.clone()),
            )
        ),
    )
    native = SimpleNamespace(
        default_joint_state=SimpleNamespace(position=torch.zeros(1)),
        joint_names=["joint"],
        ik_solver=SimpleNamespace(config=SimpleNamespace(exit_early=True)),
        trajopt_solver=SimpleNamespace(config=SimpleNamespace(num_seeds=seeds)),
        plan_cspace=Mock(),
        reset_seed=Mock(),
        graph_planner=Mock(),
        graph_seed_fitter=Mock(),
    )
    backend = SimpleNamespace(
        planner=native,
        batch_size=batch_size,
        use_cuda_graph=True,
        planning_mode=MoveType.JOINT_MOVE,
        graph_planner_algorithm="rrt",
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())
    planner._warmup_backend(backend)
    native.graph_planner.warmup.assert_called_once_with(
        num_warmup_iterations=1, max_batch_size=lanes
    )
    native.graph_seed_fitter.warmup.assert_called_once_with()
    assert native.ik_solver.config.exit_early is True


@pytest.mark.parametrize("change", ["gravity", "tcp"])
def test_changing_frame_inputs_rebuilds_a_cached_backend(change):
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(robot_uid="robot")
    offset = torch.eye(4)
    planner.robot = SimpleNamespace(
        cfg=SimpleNamespace(fpath="robot.urdf"),
        _solvers={"arm": SimpleNamespace(tcp_xpos=offset)},
    )
    planner._robot_yaml_cache_key = Mock(side_effect=lambda *args: repr(args[-1]))
    planner._timeopt_gravity = Mock(return_value=(0.0, 0.0, 0.0))
    cached = SimpleNamespace(
        planner=Mock(),
        motion_limits_key=repr(offset.tolist()),
        gravity=(0.0, 0.0, 0.0),
    )
    key = ("arm", 1, False, MoveType.EEF_MOVE)
    planner._backend_cache = {key: cached}
    assert planner._get_backend("arm", 1) is cached
    if change == "gravity":
        planner._timeopt_gravity.return_value = (0.0, 0.0, -9.81)
    else:
        offset[2, 3] = 0.2
    planner._materialize_profile = Mock(side_effect=RuntimeError("rebuild"))
    with pytest.raises(RuntimeError, match="rebuild"):
        planner._get_backend("arm", 1)
    cached.planner.close.assert_called_once()
    assert key not in planner._backend_cache


def test_runtime_robot_config_adds_only_curobo_compatibility_placeholders(tmp_path):
    config_path = tmp_path / "robot.yml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "robot_cfg": {
                    "kinematics": {
                        "base_link": "base",
                        "collision_spheres": {
                            "base": [{"center": [0.0, 0.0, 0.0], "radius": 0.1}]
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    runtime_config = CuroboPlanner._load_runtime_robot_config(str(config_path))
    kinematics = runtime_config["robot_cfg"]["kinematics"]

    assert kinematics["self_collision_buffer"] == {}
    assert kinematics["self_collision_ignore"] == {}
    persisted = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert "self_collision_buffer" not in persisted["robot_cfg"]["kinematics"]
    assert "self_collision_ignore" not in persisted["robot_cfg"]["kinematics"]


@pytest.mark.parametrize("algorithm", ["prm", "rrt"])
def test_disable_self_collision_reaches_all_curobo_rollouts(algorithm):
    class FakeCostCfg:
        def __init__(self):
            self.disable_calls = 0

        def disable_self_collision(self):
            self.disable_calls += 1

    class FakeRollout:
        def __init__(self):
            self.cost_cfg = FakeCostCfg()

        def get_cost_manager_configs(self):
            return [self.cost_cfg]

    ik_metrics = FakeRollout()
    ik_optimizer = FakeRollout()
    trajopt_metrics = FakeRollout()
    trajopt_optimizer = FakeRollout()
    graph_rollout = FakeRollout()
    planner_cfg = SimpleNamespace(
        ik_solver_config=SimpleNamespace(
            core_cfg=SimpleNamespace(
                metrics_rollout_config=ik_metrics,
                optimizer_rollout_configs=[ik_optimizer],
            )
        ),
        trajopt_solver_config=SimpleNamespace(
            core_cfg=SimpleNamespace(
                metrics_rollout_config=trajopt_metrics,
                optimizer_rollout_configs=[trajopt_optimizer],
            )
        ),
        **{
            f"{algorithm}_graph_planner_config": SimpleNamespace(
                resources_config=SimpleNamespace(rollout_config=graph_rollout)
            )
        },
    )

    CuroboPlanner._disable_curobo_self_collision_rollouts(planner_cfg)

    assert all(
        rollout.cost_cfg.disable_calls == 1
        for rollout in (
            ik_metrics,
            ik_optimizer,
            trajopt_metrics,
            trajopt_optimizer,
            graph_rollout,
        )
    )


def test_cpu_sim_resolves_current_cuda_device(monkeypatch):
    """A CPU simulation defaults cuRobo to the current CUDA device."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)

    assert _resolve_curobo_device(None, torch.device("cpu")) == torch.device("cuda:2")


def test_planning_device_rejects_cpu_selection(monkeypatch):
    """The dedicated cuRobo device can never be configured as CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    with pytest.raises(ValueError, match="must select a CUDA device"):
        _resolve_curobo_device("cpu", torch.device("cpu"))


def test_graph_capture_mode_is_forced_and_restored(monkeypatch):
    """The cuRobo adapter overrides capture mode only inside its context."""
    calls = []
    sentinel = object()

    def original_graph(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(torch.cuda, "graph", original_graph)

    with _torch_cuda_graph_capture_mode("thread_local"):
        result = torch.cuda.graph("graph", capture_error_mode="global")

    assert result is sentinel
    assert calls == [(("graph",), {"capture_error_mode": "thread_local"})]
    assert torch.cuda.graph is original_graph


def test_graph_capture_mode_rejects_unknown_value():
    """Invalid modes fail before the process-wide torch adapter is changed."""
    with pytest.raises(ValueError, match="capture_error_mode"):
        with _torch_cuda_graph_capture_mode("unsafe"):
            pass


def test_lazy_planning_capture_is_coordinated_and_released_on_error(monkeypatch):
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(robot_uid="robot")
    planner._curobo_device = torch.device("cpu")
    planner._synchronize_device = Mock()
    planner._bindings = SimpleNamespace(Runtime=SimpleNamespace(cuda_graphs=True))
    coordinator = Mock()
    coordinator.acquire_for_capture.return_value = True
    monkeypatch.setattr(
        "embodichain.lab.sim.motion.planners.curobo.curobo_planner._get_capture_coordinator",
        lambda: coordinator,
    )
    with pytest.raises(RuntimeError, match="native planning error"):
        with planner._planning_capture_scope(SimpleNamespace(use_cuda_graph=True)):
            coordinator.acquire_for_capture.assert_called_once()
            coordinator.release_for_capture.assert_not_called()
            raise RuntimeError("native planning error")
    coordinator.release_for_capture.assert_called_once()
    assert planner._synchronize_device.call_count == 2


@pytest.mark.parametrize(
    ("previous", "enabled"), [(True, False), (True, True), (False, True)]
)
def test_native_graph_mode_restores_runtime_flags_on_failure(previous, enabled):
    planner = object.__new__(CuroboPlanner)
    runtime = SimpleNamespace(cuda_graphs=previous)
    planner._bindings = SimpleNamespace(Runtime=runtime)
    with pytest.raises(RuntimeError, match="native error"):
        with planner._native_graph_mode(enabled):
            assert runtime.cuda_graphs is (previous and enabled)
            raise RuntimeError("native error")
    assert runtime.cuda_graphs is previous


# Robot YAML generation


@pytest.mark.no_sim
@pytest.mark.parametrize(
    ("authored_velocity", "runtime_velocity", "expected_velocity", "mimic_multiplier"),
    [
        (2.0, 0.3, 0.3, None),
        (1e10, 0.3, 0.3, None),
        (None, float("inf"), 0.2, None),
        (2.0, 0.0, 0.0, None),
        (0.0, 1.0, 1.0, None),
        (0.05, 0.3, 0.3, None),
        (0.4, 0.3, 0.15, -2.0),
        pytest.param(0.05, 0.05, 0.05, None, id="alohamini-lift"),
        pytest.param(1.0, 0.25, 0.25, None, id="cobotmagic-gripper-override"),
        pytest.param(0.0, float("inf"), 0.2, None, id="unspecified-gripper-speed"),
        pytest.param(0.0, float("inf"), 0.2, -2.0, id="unspecified-mimic-speeds"),
    ],
)
def test_robot_yaml_preserves_limits_through_curobo_loading(
    tmp_path,
    monkeypatch,
    authored_velocity,
    runtime_velocity,
    expected_velocity,
    mimic_multiplier,
):
    from dataclasses import replace

    pytest.importorskip("curobo")
    import dexsim.kit.meshproc as meshproc
    from curobo._src.types.robot import RobotCfg as CuroboRobotCfg
    from curobo._src.types.device_cfg import DeviceCfg

    urdf_path = tmp_path / "assets" / "robot.urdf"
    urdf_path.parent.mkdir()
    source_xml = _NO_MIMIC_URDF.replace(
        'velocity="2.0"',
        f'velocity="{authored_velocity}"' if authored_velocity is not None else "",
    )
    if mimic_multiplier is not None:
        source_xml = source_xml.replace(
            "</robot>",
            f'<link name="finger"/><joint name="follower" type="revolute">'
            '<parent link="base"/><child link="finger"/><axis xyz="0 0 1"/>'
            f'<limit effort="100" lower="-3.14" upper="3.14" velocity="{authored_velocity}"/>'
            f'<mimic joint="joint1" multiplier="{mimic_multiplier}"/>'
            "</joint></robot>",
        )
    urdf_path.write_text(source_xml, encoding="utf-8")

    class FakeRobot:
        mimic_ids = [1] if mimic_multiplier is not None else []
        mimic_parents = [0] if mimic_multiplier is not None else []
        mimic_multipliers = [mimic_multiplier] if mimic_multiplier is not None else []
        active_joint_ids = [0]
        cfg = type(
            "Cfg",
            (),
            {
                "fpath": str(urdf_path),
                "init_qpos": [0.0, 0.0] if mimic_multiplier is not None else [0.0],
            },
        )()
        joint_names = (
            ["joint1", "follower"] if mimic_multiplier is not None else ["joint1"]
        )
        control_parts = {"arm": ["joint1"]}

        def get_qvel_limits(self, **kwargs):
            return torch.full(
                (1, len(self.joint_names)), runtime_velocity, dtype=torch.float64
            )

        def get_link_names(self):
            return ["base"]

        def get_link_vert_face(self, link_name):  # noqa: ARG002
            return _unit_cube_vertices(), _cube_faces()

        def get_control_part_link_names(self, control_part):  # noqa: ARG002
            return ["link1"]

    calls = []

    def fake_sphere_fit(mesh, **kwargs):
        calls.append((mesh, kwargs))
        return (
            True,
            torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32),
            torch.tensor([0.25], dtype=torch.float32),
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(meshproc, "sphere_fit", fake_sphere_fit)
    output_path = tmp_path / "cache" / "robot.yml"

    if expected_velocity == 0:
        with pytest.raises(ValueError, match="zero velocity"):
            generate_curobo_robot_yaml(
                FakeRobot(), "arm", str(output_path), max_acceleration=0.4, device="cpu"
            )
        assert urdf_path.read_text(encoding="utf-8") == source_xml
        assert not output_path.exists()
        return

    generate_curobo_robot_yaml(
        FakeRobot(), "arm", str(output_path), max_acceleration=0.4, device="cpu"
    )

    assert len(calls) == 1
    _, kwargs = calls[0]
    assert kwargs["fit_type"] is meshproc.SphereFitType.MORPHIT
    assert kwargs["max_convex_hull_num"] == 2
    kinematics = yaml.safe_load(output_path.read_text(encoding="utf-8"))["robot_cfg"][
        "kinematics"
    ]
    assert kinematics["collision_spheres"]["base"][0]["radius"] == pytest.approx(0.25)
    assert "self_collision_buffer" not in kinematics
    assert "self_collision_ignore" not in kinematics
    assert kinematics["urdf_path"] != str(urdf_path)
    assert kinematics["asset_root_path"] == str(urdf_path.parent)
    assert urdf_path.read_text(encoding="utf-8") == source_xml

    model = CuroboRobotCfg.create(
        {"robot_cfg": {"kinematics": kinematics}},
        device_cfg=DeviceCfg(device="cpu"),
        load_collision_spheres=False,
    )
    expected = torch.tensor([[-expected_velocity], [expected_velocity]])
    torch.testing.assert_close(
        model.kinematics.get_joint_limits().acceleration, torch.tensor([[-0.4], [0.4]])
    )
    torch.testing.assert_close(model.kinematics.get_joint_limits().velocity, expected)
    # Reinitialize copied native limits with the CPU device preserved. cuRobo's
    # clone() omits device_cfg and otherwise assumes CUDA even for a CPU model.
    copied = replace(
        model.kinematics.kinematics_config,
        joint_limits=model.kinematics.get_joint_limits().clone(),
    )
    torch.testing.assert_close(copied.joint_limits.velocity, expected)
    torch.testing.assert_close(model.cspace.velocity_scale, torch.ones(1))


def test_robot_collision_visualization_reads_cache_and_live_link_pose(tmp_path):
    robot_yaml_path = tmp_path / "robot_visual.yml"
    robot_yaml_path.write_text(
        yaml.safe_dump(
            {
                "robot_cfg": {
                    "kinematics": {
                        "collision_sphere_buffer": 0.0,
                        "collision_spheres": {
                            "base": [{"center": [0.0, 0.0, 0.0], "radius": 0.1}]
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    class FakeRobot:
        def get_link_vert_face(self, link_name):  # noqa: ARG002
            return _unit_cube_vertices(), _cube_faces()

        def get_link_pose(
            self, link_name, env_ids=None, to_matrix=False  # noqa: ARG002
        ):
            pose = torch.eye(4, dtype=torch.float32)
            pose[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
            return pose.unsqueeze(0)

    geometries = visualize_curobo_robot_collision_model(
        FakeRobot(), str(robot_yaml_path), draw=False
    )

    assert [geometry["name"] for geometry in geometries] == [
        "robot_mesh/base",
        "robot_spheres",
    ]
    sphere_bounds = geometries[-1]["geometry"].get_axis_aligned_bounding_box()
    assert sphere_bounds.get_center() == pytest.approx([1.0, 2.0, 3.0])


# World YAML generation


def _unit_cube_vertices() -> torch.Tensor:
    """Return eight vertices of a unit cube centered at the origin."""
    half_extent = 0.5
    return torch.tensor(
        [
            [-half_extent, -half_extent, -half_extent],
            [half_extent, -half_extent, -half_extent],
            [half_extent, half_extent, -half_extent],
            [-half_extent, half_extent, -half_extent],
            [-half_extent, -half_extent, half_extent],
            [half_extent, -half_extent, half_extent],
            [half_extent, half_extent, half_extent],
            [-half_extent, half_extent, half_extent],
        ],
        dtype=torch.float32,
    )


def _cube_faces() -> torch.Tensor:
    """Return twelve triangle indices for :func:`_unit_cube_vertices`."""
    return torch.tensor(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [0, 3, 7],
            [0, 7, 4],
        ],
        dtype=torch.int32,
    )


def _identity_pose(
    translation: tuple[float, float, float] = (0.45, 0.0, 0.18),
) -> torch.Tensor:
    return torch.tensor(
        [*translation, 0.0, 0.0, 0.0, 1.0],
        dtype=torch.float32,
    )


def _identity_pose_matrix(
    translation: tuple[float, float, float] = (0.45, 0.0, 0.18),
) -> torch.Tensor:
    """Return an EmbodiChain homogeneous pose in ``xyz + xyzw`` semantics."""
    pose = torch.eye(4, dtype=torch.float32)
    pose[:3, 3] = torch.tensor(translation, dtype=torch.float32)
    return pose


def _identity_curobo_pose(
    translation: tuple[float, float, float] = (0.45, 0.0, 0.18),
) -> torch.Tensor:
    """Return the same identity pose serialized as cuRobo ``xyz+wxyz``."""
    return torch.tensor(
        [*translation, 1.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )


class _FakeRigidObject:
    """Expose the physical-shape and pose API required by the world generator."""

    def __init__(
        self,
        uid: str,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        pose: torch.Tensor,
        collision_shapes: list[CollisionShapeDesc] | None = None,
    ) -> None:
        self.uid = uid
        self._vertices = vertices
        self._faces = faces
        self._pose = pose
        self._collision_shapes = collision_shapes or [
            CollisionShapeDesc(
                name="shape_0",
                shape_type=RigidBodyShape.MESH,
                local_pose=torch.eye(4),
                vertices=vertices,
                triangles=faces,
            )
        ]

    def get_vertices(self, env_ids=None, scale=False):  # noqa: ARG002
        return self._vertices.unsqueeze(0)

    def get_triangles(self, env_ids=None):  # noqa: ARG002
        return self._faces.unsqueeze(0)

    def get_local_pose(self, to_matrix=False):
        if to_matrix:
            pose = torch.eye(4, dtype=torch.float32)
            pose[:3, 3] = self._pose[:3]
            return pose.unsqueeze(0)
        return self._pose.unsqueeze(0)

    def get_collision_shapes(self, env_id=0):  # noqa: ARG002
        return self._collision_shapes


def _track_convex_hull_preprocessing(monkeypatch, calls=None):
    original_compute_convex_hull = curobo_yaml._compute_convex_hull

    def tracked_compute_convex_hull(mesh):
        if calls is not None:
            calls.append(mesh)
        return original_compute_convex_hull(mesh)

    monkeypatch.setattr(
        curobo_yaml,
        "_compute_convex_hull",
        tracked_compute_convex_hull,
    )


def test_voxel_entry_computes_convex_hull_before_signed_distance(monkeypatch):
    calls = []
    _track_convex_hull_preprocessing(monkeypatch, calls)
    quaternion_xyzw = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    quaternion_xyzw /= torch.linalg.vector_norm(quaternion_xyzw)
    pose_matrix = _identity_pose_matrix()
    pose_matrix[:3, :3] = matrix_from_quat(quaternion_xyzw.unsqueeze(0))[0]

    name, fields = _convex_hull_to_voxel_entry(
        "block",
        _unit_cube_vertices(),
        _cube_faces(),
        pose_matrix,
        voxel_size=0.25,
        voxel_padding=0.25,
    )

    assert len(calls) == 1
    assert name == "block"
    expected_pose = torch.cat((pose_matrix[:3, 3], quat_xyzw_to_wxyz(quaternion_xyzw)))
    assert fields["pose"] == pytest.approx(expected_pose.tolist())
    assert fields["dims"] == pytest.approx([1.5, 1.5, 1.5])
    assert tuple(fields["feature_tensor"].shape) == (6, 6, 6)
    assert fields["feature_tensor"].amin() < 0.0
    assert fields["feature_tensor"].amax() > 0.0


def test_voxel_entry_preserves_homogeneous_object_pose(monkeypatch):
    _track_convex_hull_preprocessing(monkeypatch)
    pose = torch.eye(4, dtype=torch.float32)
    pose[:3, 3] = torch.tensor([0.45, 0.0, 0.18])

    _, fields = _convex_hull_to_voxel_entry(
        "block",
        _unit_cube_vertices(),
        _cube_faces(),
        pose,
        voxel_size=0.5,
        voxel_padding=0.0,
    )

    assert fields["pose"] == pytest.approx(_identity_curobo_pose().tolist())


@pytest.mark.parametrize(
    ("voxel_size", "voxel_padding", "match"),
    [(0.0, 0.1, "voxel_size"), (0.1, -0.1, "voxel_padding")],
)
def test_voxel_entry_rejects_invalid_settings(voxel_size, voxel_padding, match):
    with pytest.raises(ValueError, match=match):
        _convex_hull_to_voxel_entry(
            "block",
            _unit_cube_vertices(),
            _cube_faces(),
            _identity_pose_matrix(),
            voxel_size=voxel_size,
            voxel_padding=voxel_padding,
        )


def test_voxel_entry_rejects_7d_pose_to_keep_convention_unambiguous():
    with pytest.raises(ValueError, match="pose_matrix.*4, 4"):
        _convex_hull_to_voxel_entry(
            "block",
            _unit_cube_vertices(),
            _cube_faces(),
            _identity_curobo_pose(),
            voxel_size=0.25,
            voxel_padding=0.25,
        )


class _FakeDexsimMaterial:
    def __init__(self, name, color):
        self.name = name
        self.color = color
        self.transmission = None
        self.pbr_params = {}

    def set_base_color(self, color):
        self.color = color

    def get_inst(self):
        return self

    def set_transmission(self, value):
        self.transmission = value

    def set_pbr_param(self, name, *values):
        self.pbr_params[name] = values
        if name == "baseColor":
            self.color = list(values)


class _FakeDexsimActor:
    def __init__(self, mesh):
        self.mesh = mesh
        self.material = None

    def set_material(self, material):
        self.material = material


class _FakeDexsimEnv:
    def __init__(self):
        self.materials = {}
        self.actors = []
        self.loaded_paths = []
        self.removed_actors = []

    def find_material(self, name):
        return self.materials.get(name)

    def create_color_material(self, color, name, has_alpha=False):  # noqa: ARG002
        material = _FakeDexsimMaterial(name, color)
        self.materials[name] = material
        return material

    def create_pbr_material(self, name):
        material = _FakeDexsimMaterial(name, None)
        self.materials[name] = material
        return material

    def load_actor(self, mesh_path):
        import open3d as o3d

        self.loaded_paths.append(mesh_path)
        actor = _FakeDexsimActor(o3d.io.read_triangle_mesh(mesh_path))
        self.actors.append(actor)
        return actor

    def remove_actor(self, actor):
        self.removed_actors.append(actor)


def test_obstacle_collision_visualization_loads_one_combined_dexsim_actor():
    rigid_object = _FakeRigidObject(
        "block", _unit_cube_vertices(), _cube_faces(), _identity_pose()
    )
    env = _FakeDexsimEnv()

    features = torch.ones((3, 3, 3), dtype=torch.float16)
    features[1, 1, 1] = 0.0
    world_scene = {
        "voxel": {
            "block": {
                "pose": [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],
                "dims": [0.3, 0.3, 0.3],
                "voxel_size": 0.1,
                "feature_tensor": features,
            }
        }
    }
    actors = visualize_curobo_world_collision_model(
        [rigid_object], world_scene, env=env
    )

    assert actors == env.actors
    assert len(env.loaded_paths) == 1
    assert not Path(env.loaded_paths[0]).exists()
    bounds = actors[0].mesh.get_axis_aligned_bounding_box()
    assert bounds.get_center() == pytest.approx([1.0, 2.0, 3.0])
    assert bounds.get_extent() == pytest.approx([0.1, 0.1, 0.1])
    assert actors[0].material.name == "curobo_world_collision_material"
    assert actors[0].material.color == [1.0, 0.0, 0.0]
    assert actors[0].material.transmission == pytest.approx(0.55)
    assert "colorAbsorption" not in actors[0].material.pbr_params
    assert "scaleAbsorption" not in actors[0].material.pbr_params


def test_combined_collision_visualization_colors_and_cleans_two_actors(
    tmp_path, monkeypatch
):
    import dexsim

    robot_yaml_path = tmp_path / "robot_visual.yml"
    robot_yaml_path.write_text(
        yaml.safe_dump(
            {
                "robot_cfg": {
                    "kinematics": {
                        "collision_sphere_buffer": 0.01,
                        "collision_spheres": {
                            "hand": [{"center": [0.1, 0.0, 0.0], "radius": 0.1}]
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    class FakeRobot:
        def get_link_pose(
            self, link_name, env_ids=None, to_matrix=False  # noqa: ARG002
        ):
            pose = torch.eye(4, dtype=torch.float32)
            pose[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
            return pose.unsqueeze(0)

    env = _FakeDexsimEnv()
    world = SimpleNamespace(get_env=lambda: env)
    prompts = []
    monkeypatch.setattr(dexsim, "default_world", lambda: world)
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or "")

    features = torch.ones((3, 3, 3), dtype=torch.float16)
    features[1, 1, 1] = 0.0
    world_scene = {
        "voxel": {
            "block": {
                "pose": [2.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],
                "voxel_size": 0.1,
                "feature_tensor": features,
            }
        }
    }
    rigid_object = _FakeRigidObject(
        "block", _unit_cube_vertices(), _cube_faces(), _identity_pose()
    )
    visualize_curobo_collision_models(
        FakeRobot(), str(robot_yaml_path), [rigid_object], world_scene
    )

    assert len(env.actors) == 2
    robot_actor, obstacle_actor = env.actors
    robot_bounds = robot_actor.mesh.get_axis_aligned_bounding_box()
    assert robot_bounds.get_center() == pytest.approx([1.1, 2.0, 3.0])
    assert robot_bounds.get_extent() == pytest.approx([0.22, 0.22, 0.22])
    assert robot_actor.material.name == "curobo_robot_collision_material"
    assert robot_actor.material.color == [0.75, 0.75, 1.0]
    assert robot_actor.material.transmission == pytest.approx(0.55)
    obstacle_bounds = obstacle_actor.mesh.get_axis_aligned_bounding_box()
    assert obstacle_bounds.get_center() == pytest.approx([2.0, 2.0, 3.0])
    assert obstacle_bounds.get_extent() == pytest.approx([0.1, 0.1, 0.1])
    assert obstacle_actor.material.name == "curobo_world_collision_material"
    assert obstacle_actor.material.color == [1.0, 0.75, 0.75]
    assert obstacle_actor.material.transmission == pytest.approx(0.55)
    assert env.removed_actors == list(reversed(env.actors))
    assert all(not Path(path).exists() for path in env.loaded_paths)
    assert "Showing 2 cuRobo collision spheres" in prompts[0]


def test_auto_world_scene_preserves_physical_box_as_cuboid():
    box = CollisionShapeDesc(
        name="physics_box",
        shape_type=RigidBodyShape.BOX,
        local_pose=torch.eye(4),
        half_extents=torch.tensor([0.1, 0.2, 0.3]),
    )
    rigid_object = _FakeRigidObject(
        "fixture",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose((1.0, 2.0, 3.0)),
        [box],
    )

    scene_data = generate_curobo_world_scene([rigid_object])

    assert list(scene_data) == ["cuboid"]
    assert scene_data["cuboid"]["fixture"]["dims"] == pytest.approx([0.2, 0.4, 0.6])
    assert scene_data["cuboid"]["fixture"]["pose"][:3] == pytest.approx([1.0, 2.0, 3.0])


def test_mixed_collision_visualization_supports_cuboid():
    centers, radii = _world_collision_sphere_data(
        {
            "cuboid": {
                "fixture": {
                    "pose": [1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],
                    "dims": [0.2, 0.4, 0.6],
                }
            }
        }
    )

    assert centers.shape == (8, 3)
    assert radii.shape == (8,)


def test_curobo_world_pose_is_converted_from_wxyz_before_visualization():
    """cuRobo serialized poses must cross back to EmbodiChain math exactly once."""
    quaternion_xyzw = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    quaternion_xyzw /= torch.linalg.vector_norm(quaternion_xyzw)
    expected_rotation = matrix_from_quat(quaternion_xyzw)
    position = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    serialized_pose = torch.cat((position, quat_xyzw_to_wxyz(quaternion_xyzw)))

    decoded_position, decoded_rotation = _curobo_pose_to_components(serialized_pose)

    torch.testing.assert_close(decoded_position, position)
    torch.testing.assert_close(decoded_rotation, expected_rotation)


def test_world_scene_object_override_can_force_voxel(monkeypatch):
    _track_convex_hull_preprocessing(monkeypatch)
    box = CollisionShapeDesc(
        name="physics_box",
        shape_type=RigidBodyShape.BOX,
        local_pose=torch.eye(4),
        half_extents=torch.tensor([0.5, 0.5, 0.5]),
    )
    rigid_object = _FakeRigidObject(
        "room_scan",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
        [box],
    )

    scene_data = generate_curobo_world_scene(
        [rigid_object],
        overrides={"room_scan": "voxel"},
        voxel_size=0.5,
        voxel_padding=0.0,
    )

    assert list(scene_data) == ["voxel"]
    assert set(scene_data["voxel"]) == {"room_scan"}


def test_auto_world_scene_preserves_compound_shape_names_and_local_poses():
    box_pose = torch.eye(4)
    box_pose[0, 3] = 0.25
    shapes = [
        CollisionShapeDesc(
            name="box",
            shape_type=RigidBodyShape.BOX,
            local_pose=box_pose,
            half_extents=torch.tensor([0.1, 0.1, 0.1]),
        ),
        CollisionShapeDesc(
            name="sphere",
            shape_type=RigidBodyShape.SPHERE,
            local_pose=torch.eye(4),
            radius=0.15,
        ),
    ]
    rigid_object = _FakeRigidObject(
        "compound",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose((1.0, 0.0, 0.0)),
        shapes,
    )

    scene_data = generate_curobo_world_scene([rigid_object])

    assert set(scene_data) == {"cuboid", "sphere"}
    assert set(scene_data["cuboid"]) == {"compound__shape_0"}
    assert set(scene_data["sphere"]) == {"compound__shape_1"}
    assert scene_data["cuboid"]["compound__shape_0"]["pose"][:3] == pytest.approx(
        [1.25, 0.0, 0.0]
    )


def test_dynamic_compound_object_fans_out_to_shape_local_poses():
    first_pose = torch.eye(4)
    first_pose[0, 3] = 0.25
    shapes = [
        CollisionShapeDesc(
            name="first",
            shape_type=RigidBodyShape.BOX,
            local_pose=first_pose,
            half_extents=torch.ones(3),
        ),
        CollisionShapeDesc(
            name="second",
            shape_type=RigidBodyShape.SPHERE,
            local_pose=torch.eye(4),
            radius=0.1,
        ),
    ]
    rigid_object = _FakeRigidObject(
        "compound",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
        shapes,
    )
    planner = CuroboPlanner.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(
        world=CuroboWorldCfg(
            rigid_objects=[rigid_object], dynamic_obstacle_names=["compound"]
        )
    )

    obstacle_shapes = planner._dynamic_obstacle_shapes("compound")

    assert [name for name, _ in obstacle_shapes] == [
        "compound__shape_0",
        "compound__shape_1",
    ]
    assert obstacle_shapes[0][1][:3, 3].tolist() == pytest.approx([0.25, 0.0, 0.0])


def test_generate_world_scene_uses_mapping_key_instead_of_object_uid(monkeypatch):
    _track_convex_hull_preprocessing(monkeypatch)
    rigid_object = _FakeRigidObject(
        "legacy_uid",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
    )

    scene_data = generate_curobo_world_scene(
        {"registry_cube": rigid_object},
        voxel_size=0.5,
        voxel_padding=0.0,
    )

    assert set(scene_data["voxel"]) == {"registry_cube"}


@pytest.mark.parametrize(
    "shape_type",
    [RigidBodyShape.MESH, RigidBodyShape.CONVEX, RigidBodyShape.SDF],
)
def test_auto_world_scene_voxelizes_every_mesh_backed_shape(monkeypatch, shape_type):
    _track_convex_hull_preprocessing(monkeypatch)
    mesh_shape = CollisionShapeDesc(
        name="mesh_backed_shape",
        shape_type=shape_type,
        local_pose=torch.eye(4),
        vertices=_unit_cube_vertices(),
        triangles=_cube_faces(),
    )
    rigid_object = _FakeRigidObject(
        "mesh_obstacle",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
        [mesh_shape],
    )

    scene_data = generate_curobo_world_scene(
        [rigid_object],
        voxel_size=0.5,
        voxel_padding=0.0,
    )

    assert list(scene_data) == ["voxel"]


def test_mesh_backed_world_scene_rejects_oversized_voxel_grid():
    rigid_object = _FakeRigidObject(
        "mesh_obstacle",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
    )

    with pytest.raises(ValueError, match="max_voxel_count"):
        generate_curobo_world_scene(
            [rigid_object],
            voxel_size=0.1,
            voxel_padding=0.0,
            max_voxel_count=8,
        )


def test_world_scene_cache_key_includes_registry_id():
    rigid_object = _FakeRigidObject(
        "legacy_uid",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
    )
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(
        robot_uid="robot",
        world=CuroboWorldCfg(rigid_objects={"registry_cube": rigid_object}),
    )
    registry_key = planner._world_scene_cache_key(planner.cfg.world)
    planner.cfg.world = CuroboWorldCfg(
        rigid_objects={"renamed_registry_cube": rigid_object}
    )

    renamed_key = planner._world_scene_cache_key(planner.cfg.world)

    assert registry_key != renamed_key


def test_curobo_rejects_different_variant_geometry_before_cloning_worlds():
    shapes = [
        [
            CollisionShapeDesc(
                name="shape",
                shape_type=RigidBodyShape.BOX,
                local_pose=torch.eye(4),
                half_extents=torch.full((3,), size),
            )
        ]
        for size in (0.1, 1.0)
    ]
    obj = SimpleNamespace(
        uid="variant",
        cfg=SimpleNamespace(env_variants={1: object()}),
        num_instances=2,
        get_collision_shapes=lambda env_id=0, **kwargs: shapes[env_id],
        get_local_pose=lambda **kwargs: torch.eye(4).repeat(2, 1, 1),
    )
    planner = object.__new__(CuroboPlanner)
    world = CuroboWorldCfg(rigid_objects=[obj], multi_env=True)
    with pytest.raises(ValueError, match="different collision geometry"):
        planner._world_scene_cache_key(world)

    shapes[1] = [
        CollisionShapeDesc(
            name="shape",
            shape_type=RigidBodyShape.BOX,
            local_pose=torch.eye(4),
            half_extents=torch.full((3,), 0.1),
        )
    ]
    assert planner._world_scene_cache_key(world)


def test_dynamic_update_uses_registry_id_in_curobo_backend():
    rigid_object = _FakeRigidObject(
        "legacy_uid",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
    )
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(
        robot_uid="robot",
        world=CuroboWorldCfg(
            rigid_objects={"registry_cube": rigid_object},
            dynamic_obstacle_names=["registry_cube"],
        ),
    )
    planner._curobo_device = torch.device("cpu")
    planner._bindings = SimpleNamespace(Pose=lambda **kwargs: kwargs)
    updates = []
    collision_checker = SimpleNamespace(
        update_obstacle_pose=lambda name, pose, env_idx: updates.append(
            (name, pose, env_idx)
        )
    )
    backend = SimpleNamespace(
        batch_size=1,
        profile=SimpleNamespace(sim_base_to_curobo_base=None),
        sim_base_to_curobo_base_matrix=None,
        planner=SimpleNamespace(scene_collision_checker=collision_checker),
    )
    identity = torch.eye(4).unsqueeze(0)

    planner.update_dynamic_obstacles(
        {"registry_cube": identity},
        backend=backend,
        sim_base_pose_inv=identity,
    )

    assert [(name, env_idx) for name, _, env_idx in updates] == [("registry_cube", 0)]


@pytest.mark.parametrize("create_checker", [False, True])
@pytest.mark.parametrize("with_world", [False, True])
@pytest.mark.parametrize("cached_backend", [False, True])
def test_validate_joint_trajectory_checks_every_exact_sample_in_curobo_order(
    tmp_path, create_checker, with_world, cached_backend
):
    """The collision gate preserves samples and maps simulator joint order."""
    planner = object.__new__(CuroboPlanner)
    planner.cfg = CuroboPlannerCfg(
        robot_uid="robot",
        world=CuroboWorldCfg(multi_env=True),
    )
    planner._curobo_device = torch.device("cpu")
    joint_states = []
    collision_queries = []
    sphere_updates = []
    checker_configs = []
    config_path = tmp_path / "robot.yml"
    config_path.write_text(yaml.safe_dump({"robot_cfg": {"kinematics": {}}}))

    def from_position(position, *, joint_names):
        joint_states.append((position.clone(), tuple(joint_names)))
        return SimpleNamespace(position=position)

    def collision_cost(state, *, idxs_env_query):
        sample = state.position
        env_query_idx = idxs_env_query
        collision_queries.append((sample.clone(), env_query_idx.clone()))
        cost = torch.zeros((*sample.shape[:2], 3))
        if len(collision_queries) == 2:
            cost[1, 0, 2] = 0.1
        return cost

    def kinematics(sample):
        assert sample.is_contiguous()
        return SimpleNamespace(
            position=sample, robot_spheres=torch.zeros((*sample.shape[:2], 3, 4))
        )

    def update_spheres(count, *, batch_size, horizon):
        sphere_updates.append((count, batch_size, horizon))

    def make_checker(cfg=None):
        if cfg is not None:
            assert cfg.self_collision_cost is None
        return SimpleNamespace(
            get_kinematics=kinematics,
            get_bound=lambda sample: torch.where(sample > 3.1, 0.1, 0.0),
            collision_constraint=(
                SimpleNamespace(
                    forward=collision_cost, update_num_spheres=update_spheres
                )
                if with_world
                else None
            ),
        )

    def load_checker_config(**kwargs):
        checker_configs.append(kwargs)
        kinematics = kwargs["robot_config"]["robot_cfg"]["kinematics"]
        assert kinematics["self_collision_buffer"] == {}
        assert kinematics["self_collision_ignore"] == {}
        return SimpleNamespace(**kwargs, self_collision_cost=object())

    planner._bindings = SimpleNamespace(
        JointState=SimpleNamespace(from_position=from_position),
        RobotCollisionCheckerCfg=SimpleNamespace(load_from_config=load_checker_config),
        RobotCollisionChecker=make_checker,
        DeviceCfg=lambda **kwargs: kwargs,
    )
    backend = SimpleNamespace(
        sim_joint_names=["sim_left", "sim_right"],
        sim_to_curobo_col_idx=None,
        collision_checker=None if create_checker else make_checker(),
        profile=SimpleNamespace(
            robot_config_path=str(config_path),
            sim_to_curobo_joint_names={
                "sim_left": "curobo_left",
                "sim_right": "curobo_right",
            },
        ),
        planner=SimpleNamespace(
            joint_names=["curobo_right", "curobo_left"],
            scene_collision_checker=object(),
        ),
    )
    planner._backend_cache = (
        {("dual_arm", 2, False, MoveType.EEF_MOVE): backend}
        if cached_backend
        else {
            ("dual_arm", 2, False, MoveType.EEF_MOVE): SimpleNamespace(
                passive_locks={"other": 0.1}
            )
        }
    )

    def get_backend(control_part, batch_size, move_type):
        assert not cached_backend
        assert (control_part, batch_size, move_type) == (
            "dual_arm",
            2,
            MoveType.JOINT_MOVE,
        )
        return backend

    planner._get_backend = get_backend
    planner._observed_passive_locks = lambda part: {"other": 1.0}
    trajectory = torch.tensor(
        (
            ((0.0, 1.0), (0.1, 1.1), (0.2, 1.2)),
            ((2.0, 3.0), (2.1, 3.1), (2.2, 3.2)),
        ),
        dtype=torch.float32,
    )

    validity = planner.validate_joint_trajectory(
        trajectory,
        control_part="dual_arm",
    )

    assert torch.equal(
        validity,
        torch.tensor(((True, True, True), (True, not with_world, False))),
    )
    assert len(collision_queries) == (trajectory.shape[1] if with_world else 0)
    assert sphere_updates == ([(3, 2, 1)] if with_world else [])
    for sample_index, (sample, env_query_idx) in enumerate(collision_queries):
        torch.testing.assert_close(
            sample[:, 0],
            trajectory[:, sample_index].flip(dims=(-1,)),
        )
        assert torch.equal(env_query_idx, torch.tensor((0, 1), dtype=torch.int32))
    torch.testing.assert_close(joint_states[0][0], trajectory[:, 0].flip(dims=(-1,)))
    assert joint_states[0][1] == ("curobo_right", "curobo_left")
    assert len(checker_configs) == int(create_checker)
    if create_checker:
        assert (
            checker_configs[0]["scene_collision_checker"]
            is backend.planner.scene_collision_checker
        )
        assert checker_configs[0]["num_envs"] == 2
        planner.validate_joint_trajectory(trajectory, control_part="dual_arm")
        assert len(checker_configs) == 1
    assert yaml.safe_load(config_path.read_text())["robot_cfg"]["kinematics"] == {}


def test_generate_world_scene_rejects_direct_mesh_representation():
    rigid_object = _FakeRigidObject(
        "demo_block",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
    )
    with pytest.raises(ValueError, match="representation policies"):
        generate_curobo_world_scene(
            [rigid_object],
            representation="mesh",
        )


def test_generate_world_scene_supports_multiple_objects(monkeypatch):
    _track_convex_hull_preprocessing(monkeypatch)
    rigid_objects = [
        _FakeRigidObject(
            "block_a",
            _unit_cube_vertices(),
            _cube_faces(),
            _identity_pose((0.45, 0.0, 0.18)),
        ),
        _FakeRigidObject(
            "block_b",
            _unit_cube_vertices(),
            _cube_faces(),
            _identity_pose((0.0, 0.3, 0.1)),
        ),
    ]
    scene_data = generate_curobo_world_scene(
        rigid_objects,
        representation="voxel",
        voxel_size=0.5,
        voxel_padding=0.0,
    )

    assert list(scene_data) == ["voxel"]
    assert set(scene_data["voxel"]) == {"block_a", "block_b"}
    assert scene_data["voxel"]["block_b"]["pose"][:3] == pytest.approx([0.0, 0.3, 0.1])


def test_generate_world_scene_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        generate_curobo_world_scene([])


def test_registry_world_scene_rejects_missing_physical_shapes():
    rigid_object = _FakeRigidObject(
        "legacy_uid",
        torch.zeros((0, 3), dtype=torch.float32),
        torch.zeros((0, 3), dtype=torch.int64),
        _identity_pose(),
    )
    rigid_object._collision_shapes = []

    with pytest.raises(ValueError, match="Registry-backed obstacle.*no physical"):
        generate_curobo_world_scene(
            {"registry_cube": rigid_object},
        )


def test_generate_world_scene_rejects_duplicate_names(monkeypatch):
    _track_convex_hull_preprocessing(monkeypatch)
    pose = _identity_pose()
    first = _FakeRigidObject(
        "block",
        _unit_cube_vertices(),
        _cube_faces(),
        pose,
    )
    second = _FakeRigidObject(
        "block",
        _unit_cube_vertices(),
        _cube_faces(),
        pose,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        generate_curobo_world_scene([first, second], voxel_size=0.5)


def test_generate_world_scene_rejects_outer_whitespace_in_mapping_id():
    rigid_object = _FakeRigidObject(
        "legacy_uid",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
    )

    with pytest.raises(ValueError, match="without outer whitespace"):
        generate_curobo_world_scene(
            {" registry_cube": rigid_object},
        )


def test_generated_voxel_data_loads_in_curobo_scene_cfg(monkeypatch):
    pytest.importorskip("curobo")
    from curobo._src.geom.types import SceneCfg

    _track_convex_hull_preprocessing(monkeypatch)

    rigid_object = _FakeRigidObject(
        "demo_block",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
    )
    scene_data = generate_curobo_world_scene(
        [rigid_object],
        representation="voxel",
        voxel_size=0.5,
        voxel_padding=0.0,
    )

    scene = SceneCfg.create(scene_data)

    assert len(scene.voxel) == 1
    assert scene.voxel[0].name == "demo_block"
    assert scene.voxel[0].voxel_size == pytest.approx(0.5)
    assert tuple(scene.voxel[0].feature_tensor.shape) == (2, 2, 2)


def test_generated_physical_mesh_loads_as_voxel_in_curobo_scene_cfg(monkeypatch):
    pytest.importorskip("curobo")
    from curobo._src.geom.types import SceneCfg

    _track_convex_hull_preprocessing(monkeypatch)
    rigid_object = _FakeRigidObject(
        "collision_mesh",
        _unit_cube_vertices(),
        _cube_faces(),
        _identity_pose(),
    )

    scene = SceneCfg.create(
        generate_curobo_world_scene(
            [rigid_object],
            voxel_size=0.5,
            voxel_padding=0.0,
        )
    )

    assert not scene.mesh
    assert len(scene.voxel) == 1
    assert scene.voxel[0].name == "collision_mesh"


# Simulator smoke coverage


def _build_curobo_scene(sim_device: str = "cuda") -> tuple[object, object, object]:
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg
    from embodichain.lab.sim.objects import RigidObjectCfg
    from embodichain.extensions.robots import FrankaPandaCfg
    from embodichain.lab.sim.shapes import CubeCfg

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            sim_device=sim_device,
            num_envs=1,
            arena_space=2.0,
        )
    )
    robot = sim.add_robot(
        cfg=FrankaPandaCfg.from_dict({"uid": _SIM_ROBOT_UID, "robot_type": "panda"})
    )
    assert robot is not None
    block = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="block",
            shape=CubeCfg(size=_SIM_BLOCK_DIMS),
            attrs=RigidBodyPhysicsCfg(),
            body_type="static",
            init_pos=_SIM_BLOCK_POS,
            init_rot=(0.0, 0.0, 0.0),
        )
    )
    sim.prepare()
    return sim, robot, block


def _target_beyond_block(robot: object) -> torch.Tensor:
    qpos = robot.get_qpos(name=_SIM_CONTROL_PART)
    target = robot.compute_fk(
        qpos=qpos,
        name=_SIM_CONTROL_PART,
        to_matrix=True,
    )[0].clone()
    target[:3, 3] = torch.tensor(
        [0.55, 0.30, 0.45],
        device=robot.device,
    )
    return target


def _make_curobo_engine(
    block: object,
    *,
    use_cuda_graph: bool = False,
) -> object:
    from embodichain.lab.sim.atomic_skills import (
        AtomicSkillEngine,
    )
    from embodichain.lab.sim.motion.motion_generator import (
        MotionGenCfg,
        MotionGenerator,
    )

    motion_generator = MotionGenerator(
        MotionGenCfg(
            planner_cfg=CuroboPlannerCfg(
                robot_uid=_SIM_ROBOT_UID,
                world=CuroboWorldCfg(rigid_objects=[block]),
                use_cuda_graph=use_cuda_graph,
            )
        )
    )
    engine = AtomicSkillEngine(motion_generator)
    return engine


@pytest.mark.gpu
@pytest.mark.slow
def test_curobo_reuses_non_graph_backend():
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.atomic_skills import (
        SkillInvocation,
        EndEffectorPoseGoal,
        MotionPolicy,
    )

    pytest.importorskip("curobo", reason="cuRobo V2 not installed.")
    sim, robot, block = _build_curobo_scene()
    try:
        engine = _make_curobo_engine(block)
        target = _target_beyond_block(robot)
        binding = engine.bind_control_parts(
            "move_end_effector",
            {"primary": {"motion": _SIM_CONTROL_PART}},
        )

        result = engine.compile(
            (
                SkillInvocation(
                    "move_end_effector",
                    EndEffectorPoseGoal(xpos=target),
                    binding,
                    MotionPolicy(strategy="motion_gen", sample_count=80),
                ),
            ),
            context=engine.initial_context(control_dt=0.1),
        )
        success = result.plan_success
        trajectory = result.trajectory.positions
        assert bool(success.item()), "first plan failed"
        assert trajectory.shape[0] == 1

        planner = engine.motion_generator.planner
        assert planner.cfg.use_cuda_graph is False
        assert len(planner._backend_cache) == 1

        result = engine.compile(
            (
                SkillInvocation(
                    "move_end_effector",
                    EndEffectorPoseGoal(xpos=target),
                    binding,
                    MotionPolicy(strategy="motion_gen", sample_count=80),
                ),
            ),
            context=engine.initial_context(control_dt=0.1),
        )
        success = result.plan_success
        assert bool(success.item()), "second plan failed"
        assert len(planner._backend_cache) == 1
    finally:
        sim.destroy()
        SimulationManager.flush_cleanup_queue()


@pytest.mark.gpu
@pytest.mark.slow
def test_curobo_uses_accelerator_with_cpu_physics():
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.atomic_skills import (
        SkillInvocation,
        EndEffectorPoseGoal,
        MotionPolicy,
    )

    pytest.importorskip("curobo", reason="cuRobo V2 not installed.")
    sim, robot, block = _build_curobo_scene(sim_device="cpu")
    try:
        engine = _make_curobo_engine(block, use_cuda_graph=True)
        target = _target_beyond_block(robot)
        binding = engine.bind_control_parts(
            "move_end_effector",
            {"primary": {"motion": _SIM_CONTROL_PART}},
        )

        result = engine.compile(
            (
                SkillInvocation(
                    "move_end_effector",
                    EndEffectorPoseGoal(xpos=target),
                    binding,
                    MotionPolicy(strategy="motion_gen", sample_count=80),
                ),
            ),
            context=engine.initial_context(control_dt=0.1),
        )
        success = result.plan_success
        trajectory = result.trajectory.positions

        planner = engine.motion_generator.planner
        backend = next(iter(planner._backend_cache.values()))
        assert robot.device.type == "cpu"
        assert planner._curobo_device.type == "cuda"
        assert backend.use_cuda_graph is True
        assert bool(success.item()), "CPU-physics cuRobo plan failed"
        assert trajectory.device.type == "cpu"
    finally:
        sim.destroy()
        SimulationManager.flush_cleanup_queue()


def test_curobo_assembly_generates_missing_velocities_and_zeros_failed_rows() -> None:
    planner = object.__new__(CuroboPlanner)
    planner.device = planner._curobo_device = torch.device("cpu")
    result = planner._assemble_result(
        [[torch.tensor([[0.0], [1.0], [2.0]])], []],
        [[torch.tensor([0.0, 0.5, 0.5])], []],
        torch.tensor([[0.0], [3.0]]),
        torch.tensor([True, False]),
        2,
        1,
    )
    assert result.velocities is not None
    torch.testing.assert_close(result.velocities[0], torch.full((3, 1), 2.0))
    assert torch.count_nonzero(result.velocities[1]) == 0


def test_curobo_extraction_maps_native_derivatives_and_clears_padding() -> None:
    planner = object.__new__(CuroboPlanner)
    planner.device = planner._curobo_device = torch.device("cpu")
    backend = SimpleNamespace(
        curobo_joint_names_sig=None,
        curobo_to_sim_col_idx=None,
        sim_joint_names=["b", "a"],
        profile=SimpleNamespace(sim_to_curobo_joint_names={"a": "a", "b": "b"}),
    )
    position = torch.arange(12.0).reshape(2, 3, 2)
    velocity = position + 10
    result = SimpleNamespace(
        success=torch.tensor([True, True]),
        interpolated_last_tstep=torch.tensor([3, 2]),
        interpolated_trajectory=SimpleNamespace(
            position=position,
            velocity=velocity,
            acceleration=velocity + 10,
            joint_names=["a", "b"],
            dt=torch.tensor([[0.1], [0.2]]),
        ),
    )
    _, positions, dt, velocities, accelerations = planner._extract_segment(
        result, backend
    )
    torch.testing.assert_close(velocities[0], velocity[0, :, [1, 0]])
    torch.testing.assert_close(accelerations[0], (velocity + 10)[0, :, [1, 0]])
    assert torch.count_nonzero(velocities[1, 2:]) == 0
    assert torch.count_nonzero(accelerations[1, 2:]) == 0
    assert dt[1, 2] == 0


def test_curobo_assembly_preserves_native_rows_when_a_peer_has_no_derivatives() -> None:
    planner = object.__new__(CuroboPlanner)
    planner.device = planner._curobo_device = torch.device("cpu")
    q = torch.tensor([[0.0], [1.0], [2.0]])
    dt = torch.tensor([0.0, 0.5, 0.5])
    result = planner._assemble_result(
        [[q], [q]],
        [[dt], [dt]],
        torch.zeros(2, 1),
        torch.ones(2, dtype=torch.bool),
        2,
        1,
        per_env_velocities=[[torch.full_like(q, 0.7)], [None]],
    )
    torch.testing.assert_close(result.velocities[0], torch.full_like(q, 0.7))
    torch.testing.assert_close(result.velocities[1], torch.full_like(q, 2.0))


def test_curobo_failed_native_derivatives_do_not_poison_successful_peers() -> None:
    planner = object.__new__(CuroboPlanner)
    planner.device = planner._curobo_device = torch.device("cpu")
    backend = SimpleNamespace(
        curobo_joint_names_sig=None,
        curobo_to_sim_col_idx=None,
        sim_joint_names=["a"],
        profile=SimpleNamespace(sim_to_curobo_joint_names={"a": "a"}),
    )
    velocities = torch.tensor([[[0.0], [1.0]], [[float("nan")], [float("nan")]]])
    result = SimpleNamespace(
        success=torch.tensor([True, False]),
        interpolated_last_tstep=torch.tensor([2, 2]),
        interpolated_trajectory=SimpleNamespace(
            position=torch.zeros(2, 2, 1),
            velocity=velocities,
            acceleration=None,
            joint_names=["a"],
            dt=torch.tensor([[0.1], [0.1]]),
        ),
    )
    _, _, _, actual, _ = planner._extract_segment(result, backend)
    torch.testing.assert_close(actual[0], velocities[0])
    assert torch.count_nonzero(actual[1]) == 0


def test_curobo_assembly_preserves_exact_start_across_zero_time_action_boundary() -> (
    None
):
    planner = object.__new__(CuroboPlanner)
    planner.device = planner._curobo_device = torch.device("cpu")
    start = torch.tensor([[1.3, -2.1]])
    rounded = torch.nextafter(start, torch.full_like(start, torch.inf))
    path = torch.cat([rounded, start + 0.1, start + 0.2]).unsqueeze(0)
    original = path.clone()
    result = planner._assemble_result(
        [[path[0]]],
        [[torch.tensor([0.0, 0.5, 0.5])]],
        start,
        torch.tensor([True]),
        1,
        2,
    )
    # The preceding action ends at start; the next action repeats that sample
    # at dt=0. No displacement may be introduced at that shared timestamp.
    joined = torch.cat([start[:, None], result.positions], dim=1)
    assert torch.equal(joined[:, 0], joined[:, 1])
    assert torch.equal(result.positions[:, 1:], path[:, 1:])
    assert torch.equal(path, original)


def test_curobo_assembly_does_not_hide_a_real_start_mismatch() -> None:
    planner = object.__new__(CuroboPlanner)
    planner.device = planner._curobo_device = torch.device("cpu")
    start = torch.tensor([[1.3, -2.1]])
    path = torch.cat([start + 0.001, start + 0.1]).unsqueeze(0)
    result = planner._assemble_result(
        [[path[0]]],
        [[torch.tensor([0.0, 0.5])]],
        start,
        torch.tensor([True]),
        1,
        2,
    )
    assert torch.equal(result.positions, path)


def test_voxel_padding_covers_the_largest_robot_sphere(tmp_path: Path) -> None:
    robot_yaml = tmp_path / "robot.yml"
    robot_yaml.write_text(
        yaml.safe_dump(
            {
                "robot_cfg": {
                    "kinematics": {
                        "collision_sphere_buffer": 0.005,
                        "collision_spheres": {
                            "link1": [{"center": [0, 0, 0], "radius": 0.02}],
                            "link2": [
                                {"center": [0, 0, 0], "radius": 0.039},
                                {"center": [0, 0, 0.1], "radius": -1.0},
                            ],
                        },
                    }
                }
            }
        )
    )
    planner = SimpleNamespace(cfg=SimpleNamespace(collision_activation_distance=0.01))

    padding = CuroboPlanner._required_voxel_padding(planner, str(robot_yaml))

    # Largest sphere, its buffer and the activation distance.
    assert padding == pytest.approx(0.039 + 0.005 + 0.01)
    assert CuroboPlanner._required_voxel_padding(planner, "missing.yml") == 0.0


def test_static_obstacles_are_expressed_in_the_robot_base_frame() -> None:
    base = torch.eye(4)
    base[:3, 3] = torch.tensor([0.0, -0.65, 0.78])
    table_pose = torch.eye(4)[None]
    table_pose[0, :3, 3] = torch.tensor([0.0, 0.0, 0.69])
    table = SimpleNamespace(get_local_pose=lambda to_matrix=True: table_pose)
    moving = SimpleNamespace(get_local_pose=lambda to_matrix=True: table_pose)
    placed: dict[str, torch.Tensor] = {}
    planner = SimpleNamespace(
        cfg=SimpleNamespace(
            world=SimpleNamespace(
                rigid_objects={"table": table, "cup": moving},
                multi_env=False,
                dynamic_obstacle_names=["cup"],
            )
        ),
        _curobo_device=torch.device("cpu"),
        _get_sim_base_pose=lambda backend, batch: base[None].expand(batch, 4, 4),
        _sim_world_to_curobo_base_pose=lambda pose, backend, inverse: inverse @ pose,
        _dynamic_obstacle_shapes=lambda name: [(f"{name}__shape_0", torch.eye(4))],
        _update_backend_obstacle=lambda name, pose, backend: placed.__setitem__(
            name, pose
        ),
    )
    backend = SimpleNamespace(batch_size=1, control_part="left_arm")

    CuroboPlanner._place_static_obstacles(planner, backend)

    # Only the static table moves; the dynamic cup is converted on its updates.
    assert list(placed) == ["table__shape_0"]
    torch.testing.assert_close(
        placed["table__shape_0"][0, :3, 3], torch.tensor([0.0, 0.65, -0.09])
    )

    # Reusing this backend after returning to the origin restores the table.
    placed.clear()
    planner._get_sim_base_pose = lambda backend, batch: torch.eye(4)[None].expand(
        batch, 4, 4
    )
    CuroboPlanner._place_static_obstacles(planner, backend)
    torch.testing.assert_close(placed["table__shape_0"], table_pose)
    placed.clear()
    CuroboPlanner._place_static_obstacles(planner, backend)
    assert placed == {}


def test_self_collision_ignore_reads_a_tcp_tool_frame_from_its_parent_link(
    tmp_path: Path,
) -> None:
    robot_yaml = tmp_path / "robot.yml"
    kinematics = {
        "tool_frames": ["curobo_tcp"],
        "extra_links": {
            "curobo_tcp": {"link_name": "curobo_tcp", "parent_link_name": "link6"}
        },
        "collision_link_names": ["link6"],
    }
    robot_yaml.write_text(yaml.safe_dump({"robot_cfg": {"kinematics": kinematics}}))

    path = CuroboPlanner._without_extra_tool_links(str(robot_yaml))

    # The URDF has no TCP link, so the builder sees the link that carries it.
    rewritten = yaml.safe_load(Path(path).read_text())["robot_cfg"]["kinematics"]
    assert rewritten["tool_frames"] == ["link6"]
    assert "extra_links" not in rewritten
    assert yaml.safe_load(robot_yaml.read_text())["robot_cfg"]["kinematics"] == (
        kinematics
    )
    # A YAML without extra links is used as it is.
    plain = tmp_path / "plain.yml"
    plain.write_text(
        yaml.safe_dump({"robot_cfg": {"kinematics": {"tool_frames": ["link6"]}}})
    )
    assert CuroboPlanner._without_extra_tool_links(str(plain)) == str(plain)


_HELD_URDF = """<robot name="arm">
  <link name="base"/><link name="l1"/><link name="l2"/><link name="hand"/>
  <link name="finger"/><link name="other"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="hand"/></joint>
  <joint name="f" type="prismatic"><parent link="hand"/><child link="finger"/></joint>
  <joint name="o" type="revolute"><parent link="base"/><child link="other"/></joint>
</robot>
"""


def _held_object_planner(spheres: int, *, self_collision: bool = False):
    planner = object.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(
        held_object_spheres=spheres, self_collision=self_collision
    )
    planner._resolve_sim_joint_names = lambda part: ["j1", "j2", "j3"]
    return planner


def test_held_object_link_is_checked_against_the_arm_but_not_its_hand(tmp_path):
    from embodichain.lab.sim.motion.planners.curobo.payload import _PAYLOAD_LINK

    urdf = tmp_path / "arm.urdf"
    urdf.write_text(_HELD_URDF)
    links = ["base", "l1", "l2", "hand", "finger", "other"]
    config = {
        "robot_cfg": {
            "kinematics": {
                "urdf_path": str(urdf),
                "tool_frames": ["hand"],
                "collision_link_names": list(links),
                "self_collision_ignore": {},
            }
        }
    }

    _held_object_planner(8)._reserve_held_object_link(config, "arm")

    kinematics = config["robot_cfg"]["kinematics"]
    assert kinematics["collision_link_names"] == [*links, _PAYLOAD_LINK]
    assert kinematics["extra_collision_spheres"] == {_PAYLOAD_LINK: 8}
    assert kinematics["extra_links"][_PAYLOAD_LINK]["parent_link_name"] == "hand"
    ignore = kinematics["self_collision_ignore"]
    # Only the arm's own links other than the hand meet the held object.
    assert sorted(ignore[_PAYLOAD_LINK]) == ["finger", "hand", "other"]
    for link in ("base", "l1", "l2"):
        assert _PAYLOAD_LINK not in ignore[link]
    # The robot's own pairs stay unchecked without self-collision.
    assert set(ignore["l1"]) >= {"base", "l2", "hand", "finger", "other"}


def test_held_object_link_keeps_configured_self_collision_pairs(tmp_path):
    from embodichain.lab.sim.motion.planners.curobo.payload import _PAYLOAD_LINK

    urdf = tmp_path / "arm.urdf"
    urdf.write_text(_HELD_URDF)
    config = {
        "robot_cfg": {
            "kinematics": {
                "urdf_path": str(urdf),
                "tool_frames": ["hand"],
                "collision_link_names": ["base", "l1", "l2", "hand"],
                "self_collision_ignore": {"base": ["l1"], "l1": ["l2"]},
            }
        }
    }

    planner = _held_object_planner(4, self_collision=True)
    planner._reserve_held_object_link(config, "arm")

    ignore = config["robot_cfg"]["kinematics"]["self_collision_ignore"]
    assert ignore["base"] == ["l1"]
    assert ignore["l1"] == ["l2"]
    assert ignore["hand"] == [_PAYLOAD_LINK]
    assert ignore[_PAYLOAD_LINK] == ["hand"]


def test_held_object_spheres_are_fitted_once_per_mesh(monkeypatch):
    from embodichain.lab.sim.motion.planners.curobo.payload import CuroboHeldObject

    planner = _held_object_planner(4)
    fits = []

    def fit(held):
        fits.append(held.object_id)
        return torch.tensor([[0.0, 0.0, 0.0, 0.02]] * 4)

    monkeypatch.setattr(planner, "_fit_held_object_spheres", fit)
    held = CuroboHeldObject(
        object_id="can",
        vertices=torch.eye(4, 3),
        triangles=torch.tensor([[0, 1, 2], [0, 2, 3]]),
        object_pose=torch.eye(4)[None],
    )
    options = CuroboPlanOptions(held_objects={"left_arm": held})
    start = torch.zeros(1, 6)

    first = planner._held_object_payload(options, "left_arm", start)
    second = planner._held_object_payload(options, "left_arm", start)

    assert fits == ["can"]
    assert first.control_part == "left_arm" and len(first.spheres) == 4
    assert torch.equal(first.spheres, second.spheres)
    # Another arm's plan and a planner without reserved spheres plan empty-handed.
    assert planner._held_object_payload(options, "right_arm", start) is None
    assert (
        _held_object_planner(0)._held_object_payload(options, "left_arm", start) is None
    )


def test_motion_generator_binds_held_objects_only_for_a_supporting_planner():
    from embodichain.lab.sim.motion.motion_generator import MotionGenerator

    mesh = dict(
        object_id="can",
        vertices=torch.eye(4, 3),
        triangles=torch.tensor([[0, 1, 2], [0, 2, 3]]),
        object_pose=torch.eye(4)[None],
    )
    generator = object.__new__(MotionGenerator)
    generator.planner = SimpleNamespace(
        cfg=SimpleNamespace(held_object_spheres=0),
        default_plan_options=CuroboPlanOptions,
    )
    assert generator.supports_held_objects is False
    assert generator.bind_held_object(None, control_part="left_arm", **mesh) is None

    generator.planner.cfg.held_object_spheres = 16
    caller = CuroboPlanOptions()
    bound = generator.bind_held_object(caller, control_part="left_arm", **mesh)
    assert caller.held_objects is None
    assert bound.held_objects["left_arm"].object_id == "can"

    limited = generator.with_held_object_segments(bound, 1)
    assert limited.held_object_segments == 1 and bound.held_object_segments is None
    assert generator.with_held_object_segments(caller, 1) is caller


def test_nearest_ik_goal_tries_distinct_solutions_nearest_first(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    planner = object.__new__(CuroboPlanner)
    planner._curobo_device = "cpu"
    planner._planning_capture_scope = lambda backend: nullcontext()
    planner._to_curobo_joint_state = lambda q, backend: SimpleNamespace(position=q)
    planner._to_curobo_joint_goal = lambda q, backend: q
    solutions = torch.tensor(
        [[[3.0, 0.0], [1.0, 0.0], [1.001, 0.0], [2.0, 0.0], [0.5, 0.0], [9.0, 9.0]]]
    )
    ik = SimpleNamespace(
        solution=solutions,
        success=torch.tensor([[True, True, True, True, False, True]]),
    )
    goals, seeds = [], []

    def plan_cspace(goal, start, **kwargs):
        goals.append(goal[0, 1].item())
        return SimpleNamespace(success=torch.tensor([goal[0, 1].item() == 2.0]))

    pose_backend = SimpleNamespace(
        planner=SimpleNamespace(
            ik_solver=SimpleNamespace(
                solve_pose=lambda *a, **k: seeds.append(k["seed_config"]) or ik
            ),
            trajopt_solver=SimpleNamespace(config=SimpleNamespace(num_seeds=6)),
        ),
        sim_to_curobo_col_idx=torch.tensor([1, 0]),
    )
    joint_backend = SimpleNamespace(planner=SimpleNamespace(plan_cspace=plan_cspace))
    start = torch.zeros(1, 2)

    result, backend = planner._plan_pose_to_nearest_ik(
        "goal", start, pose_backend, joint_backend, max_attempts=1
    )

    # IK also starts from the current joints; simulator order is the reverse
    # of cuRobo order in this backend.
    assert torch.equal(seeds[0], start.reshape(1, 1, 2))
    assert backend is joint_backend and bool(result.success.all())
    assert goals == [1.0, 2.0]
    goals.clear()
    joint_backend.planner.plan_cspace = lambda goal, start, **kwargs: (
        goals.append(goal[0, 1].item())
        or SimpleNamespace(success=torch.tensor([False]))
    )
    assert (
        planner._plan_pose_to_nearest_ik(
            "goal", start, pose_backend, joint_backend, max_attempts=1
        )
        is None
    )
    # Nearest first, the near-duplicate skipped, the failed 0.5 never offered.
    assert goals == [1.0, 2.0, 3.0]


def test_a_held_object_that_blocks_the_motion_is_planned_without():
    from embodichain.lab.sim.motion.planners.curobo.payload import CuroboPayload

    planner = object.__new__(CuroboPlanner)
    events = []
    planner._attach_payload = lambda backend, held, start: events.append("attach")
    planner._release_held_object = lambda carrying: carrying and events.append(
        "release"
    )
    outcomes = iter([False, True])

    def plan_segments(*args, carrying=None):
        events.append("plan with" if carrying else "plan without")
        return SimpleNamespace(success=torch.tensor([next(outcomes)]))

    planner._plan_segments = plan_segments
    held = CuroboPayload(
        object_id="bin",
        control_part="left_arm",
        spheres=torch.tensor([[0.0, 0.0, 0.0, 0.05]]),
        object_pose=torch.eye(4)[None],
    )
    backends = {MoveType.EEF_MOVE: object()}

    result = planner._plan_carrying(
        held, [], torch.zeros(1, 6), backends, CuroboPlanOptions(), None
    )

    assert bool(result.success.all())
    assert events == ["attach", "plan with", "release", "plan without"]
    events.clear()
    outcomes = iter([True])
    planner._plan_carrying(
        None, [], torch.zeros(1, 6), backends, CuroboPlanOptions(), None
    )
    assert events == ["plan without"]


def test_dynamic_obstacles_are_switched_per_plan():
    planner = object.__new__(CuroboPlanner)
    planner.cfg = SimpleNamespace(
        world=SimpleNamespace(dynamic_obstacle_names=["can", "pot"], multi_env=False)
    )
    planner._dynamic_obstacle_shapes = lambda name: [(f"{name}_0", None)]
    calls = []
    checker = SimpleNamespace(
        enable_obstacle=lambda name, enable, env_idx: calls.append((name, enable))
    )
    backend = SimpleNamespace(
        planner=SimpleNamespace(scene_collision_checker=checker),
        batch_size=1,
        control_part="right_arm",
        disabled_obstacles=frozenset(),
    )

    planner._switch_dynamic_obstacles(backend, ())
    assert calls == []
    planner._switch_dynamic_obstacles(backend, ("can",))
    assert calls == [("can_0", False), ("pot_0", True)]
    calls.clear()
    planner._switch_dynamic_obstacles(backend, ("can",))
    assert calls == []
    # A later plan that leaves nothing out checks the object again.
    planner._switch_dynamic_obstacles(backend, ())
    assert calls == [("can_0", True), ("pot_0", True)]
    with pytest.raises(ValueError, match="not configured"):
        planner._switch_dynamic_obstacles(backend, ("table",))
