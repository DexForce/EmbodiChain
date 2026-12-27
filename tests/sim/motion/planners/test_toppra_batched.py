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

from __future__ import annotations

from collections.abc import Iterator
import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from embodichain.lab.sim.motion.planners.utils import TrajectorySampleMethod

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.motion.planners.toppra_planner import ToppraPlanner


class _UnboundedRobot:
    """Supply real planner limit metadata without constructing a simulator."""

    mimic_ids = ()
    mimic_parents = ()
    mimic_multipliers = ()
    control_parts = {}

    def __init__(self, dofs: int = 1, speed: float = 1000.0) -> None:
        self.joint_names = [f"joint_{index}" for index in range(dofs)]
        self.speed = speed

    def get_qpos_limits(self, *, joint_ids, env_ids=None) -> torch.Tensor:
        limits = torch.tensor([-torch.inf, torch.inf], dtype=torch.float64)
        return limits.expand(256, len(joint_ids), 2)

    def get_qvel_limits(self, *, joint_ids: list[int]) -> torch.Tensor:
        return torch.full((256, len(joint_ids)), self.speed, dtype=torch.float64)


@pytest.mark.no_sim
@pytest.mark.parametrize("stopped", [False, True])
def test_planner_preserves_double_samples_from_float32_waypoints(stopped: bool) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.device = torch.device("cpu")
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    result = planner.plan(
        [PlanState.from_qpos(torch.tensor([[q]])) for q in (2.8, 2.81)],
        ToppraPlanOptions(
            constraints={"velocity": 2.0, "acceleration": 4.0},
            sample_method=TrajectorySampleMethod.TIME,
            sample_interval=0.001,
            stop_at_waypoints=stopped,
        ),
    )
    assert result.success.tolist() == [True]
    assert result.positions.dtype == result.dt.dtype == torch.float64
    velocity = result.positions.diff(dim=1) / result.dt[:, 1:, None]
    acceleration = velocity.diff(dim=1) / result.dt[:, 2:, None]
    assert acceleration.abs().max() <= 4.0 + 1e-7
    assert result.dt.max() <= 0.001


@pytest.mark.no_sim
def test_planner_defaults_use_time_sampling_without_a_sample_count() -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot(7)
    planner.device = torch.device("cpu")
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    options = planner.default_plan_options()
    assert options.sample_method is TrajectorySampleMethod.TIME
    assert options.stop_at_waypoints is False
    result = planner.plan(
        [PlanState.from_qpos(torch.full((1, 7), q)) for q in (0.0, 0.2)], options
    )
    assert result.success.all() and result.duration[0] > 0
    assert result.dt.max() <= options.sample_interval + 1e-6


@pytest.mark.no_sim
@pytest.mark.parametrize("removed", ["backend", "max_workers", "mp_context"])
def test_removed_process_configuration_is_rejected(removed: str) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import ToppraPlannerCfg

    with pytest.raises(TypeError, match=removed):
        ToppraPlannerCfg(robot_uid="unused", **{removed: None})


@pytest.mark.no_sim
def test_planner_batch_matches_offline_numpy_reference() -> None:
    from embodichain.compute.trajectory._toppra import _NumpyToppra
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    points = np.random.default_rng(712).normal(size=(3, 4, 2)).astype(np.float32)
    tensor = torch.from_numpy(points)
    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot(2)
    planner.device = torch.device("cpu")
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    result = planner.plan(
        [PlanState.from_qpos(tensor[:, k]) for k in range(4)],
        ToppraPlanOptions(
            constraints={"velocity": 1.0, "acceleration": 2.0},
            sample_method=TrajectorySampleMethod.QUANTITY,
            sample_interval=33,
        ),
    )
    assert result.success.all()
    for row, values in enumerate(points):
        reference = _NumpyToppra(values, 1.0, 2.0)
        expected = reference.sample(np.linspace(0, reference.duration, 33))
        for key, value in zip(("positions", "velocities", "accelerations"), expected):
            np.testing.assert_allclose(
                getattr(result, key)[row], value, rtol=1e-6, atol=1e-6
            )
        assert result.duration[row].item() == pytest.approx(
            reference.duration, rel=1e-6
        )


# Numerical contracts are also exercised without the simulation adapter in
# tests/compute/test_toppra.py.


@pytest.fixture(scope="class")
def robot_scene() -> Iterator[SimulationManager]:
    from embodichain.extensions.robots import CobotMagicCfg
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg

    sim = SimulationManager(
        SimulationManagerCfg(headless=True, device="cpu", num_envs=2)
    )
    try:
        sim.add_robot(
            cfg=CobotMagicCfg.from_dict(
                {"uid": "t", "init_pos": [0, 0, 0.7775], "init_qpos": [0.0] * 16}
            )
        )
        sim.prepare()
        yield sim
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


class TestToppraPlanBatched:
    @pytest.fixture
    def planner(self, robot_scene: SimulationManager) -> ToppraPlanner:
        from embodichain.lab.sim.motion.planners.toppra_planner import (
            ToppraPlanner,
            ToppraPlannerCfg,
        )

        return ToppraPlanner(
            ToppraPlannerCfg(robot_uid="t", sim_instance_id=robot_scene.instance_id)
        )

    def test_plan_batched_quantity_uniform_N(self, planner: ToppraPlanner) -> None:
        from embodichain.lab.sim.motion.planners.utils import (
            PlanState,
            TrajectorySampleMethod,
        )
        from embodichain.lab.sim.motion.planners.toppra_planner import ToppraPlanOptions

        assert planner.device == torch.device("cpu")
        B, dofs = 2, 6
        wp = torch.zeros(B, dofs)
        wp[:, 0] = torch.linspace(0.0, 0.4, B)
        states = [
            PlanState.from_qpos(torch.zeros(B, dofs)),
            PlanState.from_qpos(wp),
        ]
        opts = ToppraPlanOptions(
            control_part="left_arm",
            sample_method=TrajectorySampleMethod.QUANTITY,
            sample_interval=15,
            constraints={"velocity": 1.0, "acceleration": 2.0},
        )
        r = planner.plan(states, opts)
        assert r.success.shape == (B,)
        assert r.success.all().item()
        assert r.positions.shape == (B, 15, dofs)

    def test_plan_batched_time_tailpads(self, planner: ToppraPlanner) -> None:
        from embodichain.lab.sim.motion.planners.utils import (
            PlanState,
            TrajectorySampleMethod,
        )
        from embodichain.lab.sim.motion.planners.toppra_planner import ToppraPlanOptions

        B, dofs = 2, 6
        wp = torch.zeros(B, dofs)
        wp[:, 0] = torch.tensor([0.1, 0.9])  # different durations
        states = [
            PlanState.from_qpos(torch.zeros(B, dofs)),
            PlanState.from_qpos(wp),
        ]
        opts = ToppraPlanOptions(
            control_part="left_arm",
            sample_method=TrajectorySampleMethod.TIME,
            sample_interval=0.05,
            constraints={"velocity": 1.0, "acceleration": 2.0},
        )
        r = planner.plan(states, opts)
        assert r.success.shape == (B,)
        assert r.positions.shape[0] == B
        assert r.duration.shape == (B,)

        # The env with the SHORTEST duration got tail-padded; its trailing
        # padded rows must equal its last real waypoint (held pose) and the
        # padded tail must be constant.
        shortest_env = int(r.duration.argmin().item())
        longest_env = int(r.duration.argmax().item())
        tail = r.positions[shortest_env]  # (max_n, DOF)
        max_n = tail.shape[0]
        # Reconstruct n_real for the shortest env the same way the worker does.
        n_real = max(2, int(math.ceil(r.duration[shortest_env].item() / 0.05)) + 1)
        # The longest env should not be padded (its n_real == max_n).
        assert (r.dt[longest_env, 1:] > 0).all()
        # Shortest env must actually have been padded (otherwise the test
        # isn't exercising the tail-pad branch).
        assert n_real < max_n, "expected shortest env to be tail-padded"
        held = tail[n_real - 1]  # last real waypoint
        padded = tail[n_real:]  # all padded rows
        assert torch.allclose(padded, held.expand(padded.shape))


@pytest.mark.no_sim
def test_single_row_stationary_path_returns_two_samples() -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot(6)
    planner.device = torch.device("cpu")
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    hold = PlanState.single(qpos=torch.zeros(6))
    options = ToppraPlanOptions(
        sample_method=TrajectorySampleMethod.TIME,
        sample_interval=0.1,
        constraints={"velocity": 1.0, "acceleration": 2.0},
    )
    result = planner.plan([hold, hold], options=options)
    assert result.success.tolist() == [True]
    assert result.positions.shape == (1, 2, 6)
    assert result.duration.item() == 0.0
    assert planner.is_satisfied_constraint(
        result.velocities, result.accelerations, options.constraints
    )


@pytest.mark.no_sim
def test_planner_preserves_batch_timing_and_failures() -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cpu")
    states = [
        PlanState.from_qpos(torch.tensor([[0.0], [0.0], [2.0]])),
        PlanState.from_qpos(torch.tensor([[1.0], [float("nan")], [2.0]])),
    ]
    result = planner.plan(
        states,
        ToppraPlanOptions(
            constraints={"velocity": [[-0.5, 1.0]], "acceleration": [[-2.0, 1.0]]},
            sample_method=TrajectorySampleMethod.TIME,
            sample_interval=0.03,
        ),
    )
    assert result.success.tolist() == [True, False, True]
    assert result.duration[0] > 0
    assert result.duration[1:].count_nonzero() == 0
    assert result.positions[2].eq(2.0).all()
    assert result.velocities[2].count_nonzero() == 0
    assert result.dt.max() <= 0.03
    from embodichain.compute.trajectory._toppra import _NumpyToppra

    reference = _NumpyToppra(np.array([[0.0], [1.0]]), [[-0.5, 1.0]], [[-2.0, 1.0]])
    times = np.linspace(0, reference.duration, result.positions.shape[1])
    np.testing.assert_allclose(
        result.positions[0], reference.sample(times)[0], atol=1e-6
    )
    np.testing.assert_allclose(result.dt[0], np.diff(times, prepend=0), atol=1e-6)


@pytest.mark.no_sim
def test_in_tree_planner_invalid_limits_rejected_before_dispatch() -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cpu")
    with pytest.raises(ValueError, match="nonnegative"):
        planner.plan(
            [
                PlanState.from_qpos(torch.zeros(1, 1)),
                PlanState.from_qpos(torch.ones(1, 1)),
            ],
            ToppraPlanOptions(
                sample_method=TrajectorySampleMethod.QUANTITY,
                constraints={"velocity": -1.0, "acceleration": 2.0},
                sample_interval=10,
            ),
        )


@pytest.mark.no_sim
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_cuda_planner_keeps_plan_on_device(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cuda")
    points = torch.tensor(
        [
            [[0.0], [0.4]],
            [[1.0], [1.0]],
            [[0.0], [float("nan")]],
        ],
        device="cuda",
        dtype=dtype,
    )
    states = [PlanState.from_qpos(points[:, i]) for i in range(2)]
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            raise AssertionError("CUDA planning must not copy waypoints to CPU")

        patch.setattr(torch.Tensor, "cpu", forbidden)
        result = planner.plan(
            states,
            ToppraPlanOptions(
                sample_method=TrajectorySampleMethod.QUANTITY, sample_interval=128.9
            ),
        )
    assert result.success.tolist() == [True, True, False]
    assert result.positions.is_cuda and result.dt.is_cuda
    assert result.positions.shape == (3, 128, 1)
    assert result.positions.dtype == result.dt.dtype == torch.float64
    assert result.duration[0] > 0
    assert result.duration[1:].count_nonzero() == 0
    torch.testing.assert_close(result.positions[0, -1], points[0, -1].double())


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.float32, torch.float64, torch.int64]
)
@pytest.mark.parametrize("quantity", [20, 20.0, 20.9])
def test_planner_double_output_and_quantity_coercion(
    dtype: torch.dtype, quantity: float | int
) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cpu")
    result = planner.plan(
        [
            PlanState.from_qpos(torch.zeros(1, 1, dtype=dtype)),
            PlanState.from_qpos(torch.ones(1, 1, dtype=dtype)),
        ],
        ToppraPlanOptions(
            sample_method=TrajectorySampleMethod.QUANTITY, sample_interval=quantity
        ),
    )
    assert result.success.tolist() == [True]
    assert result.positions.shape == (1, 20, 1)
    for values in (
        result.positions,
        result.velocities,
        result.accelerations,
        result.dt,
    ):
        assert values.dtype == torch.float64


@pytest.mark.no_sim
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_planner_preserves_waypoint_gradients_and_duration_contract(
    dtype: torch.dtype,
) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cpu")
    # Use a non-leaf input to verify gradients reach the caller's computation.
    parameter = torch.tensor([[0.365]], dtype=dtype, requires_grad=True)
    distance = 2 * parameter
    result = planner.plan(
        [
            PlanState.from_qpos(torch.zeros_like(distance)),
            PlanState.from_qpos(distance),
        ],
        ToppraPlanOptions(
            sample_method=TrajectorySampleMethod.QUANTITY,
            constraints={"velocity": 100.0, "acceleration": 2.0},
            sample_interval=17,
        ),
    )
    assert result.success.all()
    assert result.positions.dtype == torch.float64
    assert result.positions.requires_grad and result.duration.requires_grad
    result.duration.sum().backward()
    expected = result.duration.detach().to(dtype) / (2 * parameter.detach().flatten())
    torch.testing.assert_close(parameter.grad.flatten(), expected)


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "sampling", [TrajectorySampleMethod.TIME, TrajectorySampleMethod.QUANTITY]
)
def test_planner_autograd_routes_trainable_limits_without_trainable_waypoints(
    sampling: TrajectorySampleMethod,
) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cpu")
    parameter = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    acceleration = parameter.exp()  # Verify the caller's graph is preserved.
    result = planner.plan(
        [
            PlanState.from_qpos(torch.zeros(1, 1)),
            PlanState.from_qpos(torch.full((1, 1), 0.73)),
        ],
        ToppraPlanOptions(
            constraints={"velocity": 100.0, "acceleration": acceleration},
            sample_method=sampling,
            sample_interval=0.13 if sampling == TrajectorySampleMethod.TIME else 17,
        ),
    )
    assert result.success.all() and result.duration.requires_grad
    assert result.positions.dtype == torch.float64
    result.duration.sum().backward()
    torch.testing.assert_close(
        parameter.grad, -result.duration.sum().detach().double() / 2
    )


@pytest.mark.no_sim
def test_no_grad_planning_accepts_trainable_inputs_as_constants() -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cpu")
    end = torch.ones(1, 1, requires_grad=True)
    limit = torch.tensor(1.0, requires_grad=True)
    with torch.no_grad():
        result = planner.plan(
            [PlanState.from_qpos(torch.zeros_like(end)), PlanState.from_qpos(end)],
            ToppraPlanOptions(
                sample_method=TrajectorySampleMethod.QUANTITY,
                constraints={"velocity": limit, "acceleration": 2 * limit},
                sample_interval=17,
            ),
        )
    assert result.success.all() and not result.duration.requires_grad


@pytest.mark.no_sim
def test_toppra_option_copies_preserve_tensor_graphs_and_isolate_containers() -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import ToppraPlanOptions

    parameter = torch.tensor(0.6, requires_grad=True)
    limit = parameter.exp()
    options = ToppraPlanOptions(constraints={"velocity": [1.0], "acceleration": limit})
    copied = options.copy()
    assert copied.constraints is not options.constraints
    assert copied.constraints["acceleration"] is limit
    copied.constraints["velocity"][0] = 2.0
    assert options.constraints["velocity"] == [1.0]
    assert ToppraPlanOptions().constraints == {"velocity": None, "acceleration": None}


@pytest.mark.no_sim
def test_motion_generator_keeps_toppra_gradients_and_native_samples() -> None:
    from embodichain.lab.sim.motion.motion_generator import (
        MotionGenerator,
        MotionGenOptions,
    )
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cpu")
    generator = object.__new__(MotionGenerator)
    generator.planner = planner
    generator.device = planner.device
    distance = torch.tensor([[0.73]], dtype=torch.float64, requires_grad=True)
    parameter = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    result = generator.generate(
        [
            PlanState.from_qpos(torch.zeros_like(distance)),
            PlanState.from_qpos(distance),
        ],
        MotionGenOptions(
            sample_count=29,
            plan_opts=ToppraPlanOptions(
                sample_method=TrajectorySampleMethod.QUANTITY,
                constraints={"velocity": 100.0, "acceleration": parameter.exp()},
                sample_interval=17,
            ),
        ),
    )
    assert result.success.all() and result.positions.shape == (1, 17, 1)
    duration = result.duration.sum()
    dq, da = torch.autograd.grad(duration, (distance, parameter))
    torch.testing.assert_close(dq, duration.detach().double() / (2 * distance.detach()))
    torch.testing.assert_close(da, -duration.detach().double() / 2)


@pytest.mark.no_sim
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cuda_time_planner_backward_preserves_input_gradients(
    dtype: torch.dtype,
) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cuda")
    distance = torch.tensor([[0.73]], device="cuda", dtype=dtype, requires_grad=True)
    acceleration = torch.tensor(1.7, device="cuda", requires_grad=True)
    options = ToppraPlanOptions(
        constraints={"velocity": 100.0, "acceleration": acceleration},
        sample_method=TrajectorySampleMethod.TIME,
        sample_interval=0.13,
    )
    result = planner.plan(
        [
            PlanState.from_qpos(torch.zeros_like(distance)),
            PlanState.from_qpos(distance),
        ],
        options,
    )
    duration = result.duration.sum()
    dq, da = torch.autograd.grad(duration, (distance, acceleration))
    assert result.success.all() and dq.is_cuda and da.is_cuda
    expected_dq = duration.detach().double() / (2 * distance.detach().double())
    torch.testing.assert_close(dq, expected_dq.to(dtype))
    torch.testing.assert_close(
        da, (-duration.detach() / (2 * acceleration.detach())).to(da.dtype)
    )


@pytest.mark.no_sim
def test_cpu_planner_never_starts_process_workers(monkeypatch) -> None:
    from multiprocessing.process import BaseProcess
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.compute.trajectory._toppra_warp import _retime_toppra_warp
    from embodichain.lab.sim.motion.planners.utils import PlanState

    def forbidden(*args, **kwargs):
        raise AssertionError("TOPPRA planning must not start a process")

    monkeypatch.setattr(BaseProcess, "start", forbidden)
    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot(7)
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device("cpu")
    points = torch.zeros(32, 4, 7)
    points[:, :, 0] = torch.linspace(0.0, 1.0, 4)
    actual = planner.plan(
        [PlanState.from_qpos(points[:, index]) for index in range(4)],
        ToppraPlanOptions(
            sample_method=TrajectorySampleMethod.QUANTITY,
            constraints={"velocity": 1.0, "acceleration": 2.0},
            sample_interval=17,
        ),
    )
    reference = _retime_toppra_warp(
        points, 1.0, 2.0, sample_count=17, output_dtype=torch.float64
    )
    for key, value in reference.items():
        torch.testing.assert_close(getattr(actual, key), value, rtol=0, atol=0)
    planner.close()
    planner.close()
    assert actual.success.all()


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("grad", [False, True])
def test_shared_cpu_retimer_preserves_cleanup_across_batch_sizes(dtype, grad) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import retime_joint_paths

    # float32(1e-6) crosses the NumPy cleanup boundary after double promotion.
    # The same input must keep the same spline in single/batched/grad routes.
    points = torch.tensor([[[0.0], [1e-6], [0.5]]], dtype=dtype, requires_grad=grad)
    limits = {"velocity": 1.0, "acceleration": 2.0}
    single = retime_joint_paths(points, constraints=limits, sample_interval=17)
    batch = retime_joint_paths(
        points.repeat(2, 1, 1), constraints=limits, sample_interval=17
    )
    assert single.success.all() and batch.success.all()
    assert single.positions.dtype == batch.positions.dtype == torch.float64
    for key in ("positions", "velocities", "accelerations", "dt"):
        torch.testing.assert_close(
            getattr(single, key)[0], getattr(batch, key)[0], rtol=0, atol=0
        )


@pytest.mark.no_sim
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("requested", [0.3, 0.9])
def test_planner_limit_gradients_survive_runtime_speed_caps(
    device: str, requested: float
) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot(speed=0.5)
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner.device = torch.device(device)
    states = [
        PlanState.from_qpos(torch.tensor([[q]], device=device)) for q in (0.0, 2.0)
    ]
    parameter = torch.tensor(
        requested, dtype=torch.float64, device=device, requires_grad=True
    )

    def solve(velocity: torch.Tensor):
        return planner.plan(
            states,
            ToppraPlanOptions(
                constraints={"velocity": velocity, "acceleration": 1000.0},
                sample_method=TrajectorySampleMethod.QUANTITY,
                sample_interval=101,
            ),
        )

    result = solve(parameter)
    assert result.success.all() and result.duration.requires_grad
    assert result.velocities.abs().max() <= 0.5 + 1e-6
    derivative = torch.autograd.grad(result.duration.sum(), parameter)[0]
    if requested > 0.5:
        assert derivative == 0
    else:
        # An unsaturated speed request remains connected through the CPU
        # runtime-limit intersection and the device-local Warp timing solve.
        epsilon = 1e-3
        numerical = (
            solve(parameter.detach() + epsilon).duration.sum()
            - solve(parameter.detach() - epsilon).duration.sum()
        ) / (2 * epsilon)
        assert derivative < 0 and derivative.device == parameter.device
        torch.testing.assert_close(derivative, numerical.double(), rtol=3e-3, atol=3e-3)


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_shared_retimer_failure_uses_double_output(dtype: torch.dtype) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import retime_joint_paths

    result = retime_joint_paths(
        torch.zeros(1, 2, 1, dtype=dtype),
        constraints={"velocity": -1.0, "acceleration": 2.0},
        sample_interval=17,
    )
    assert not result.success.any()
    for key in ("positions", "velocities", "accelerations", "dt"):
        value = getattr(result, key)
        assert value.dtype == torch.float64 and value.count_nonzero() == 0


@pytest.mark.no_sim
@pytest.mark.parametrize("batch", [1, 4])
def test_stopped_waypoints_keep_rest_goals_on_exact_control_grid(batch: int) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    def _trajectory_derivatives(
        positions: torch.Tensor,
        dt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        keep = torch.ones(positions.shape[0], dtype=torch.bool, device=positions.device)
        keep[1:] = dt[1:] > 0
        positions = positions[keep]
        steps = dt[keep][1:].to(positions.dtype)
        velocity = positions.diff(dim=0) / steps.unsqueeze(-1)
        midpoint_gaps = 0.5 * (steps[1:] + steps[:-1])
        acceleration = velocity.diff(dim=0) / midpoint_gaps.unsqueeze(-1)
        centre_gaps = (steps[:-2] + steps[1:-1] + steps[2:]) / 3.0
        jerk = acceleration.diff(dim=0) / centre_gaps.unsqueeze(-1)
        return velocity, acceleration, jerk

    # Analytic rest-to-rest times with v=1,a=2: 1.5s for distance1,
    # .5s for distance.125. Round each segment up to the .04s clock.
    points = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.125, 0.0],
            [0.0, 0.125, float("nan")],
            [2.0, 2.0, 2.0],
        ]
    )[:batch, :, None]
    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.device = torch.device("cpu")
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    result = planner.plan(
        [PlanState.from_qpos(points[:, k]) for k in range(3)],
        ToppraPlanOptions(
            stop_at_waypoints=True,
            sample_interval=0.04,
            constraints={"velocity": 1.0, "acceleration": 2.0},
        ),
    )
    assert result.success.tolist() == (
        [True] if batch == 1 else [True, True, False, True]
    )
    for row, (duration, stop_index, goal) in enumerate(
        [(3.04, 38, 1.0), (1.04, 13, 0.125)][:batch]
    ):
        assert result.duration[row].item() == pytest.approx(duration, abs=1e-5)
        assert result.positions[row, stop_index, 0].item() == pytest.approx(
            goal, abs=1e-6
        )
        assert result.velocities[row, stop_index, 0].item() == 0
        positive = result.dt[row] > 0
        torch.testing.assert_close(
            result.dt[row, positive], torch.full_like(result.dt[row, positive], 0.04)
        )
        velocity, acceleration, _ = _trajectory_derivatives(
            result.positions[row], result.dt[row]
        )
        assert float(velocity.abs().max()) <= 1.001
        assert float(acceleration.abs().max()) <= 2.002
        tail = int(round(duration / 0.04)) + 1
        assert not bool(result.positions[row, tail:].any())
        assert not bool(result.velocities[row, tail:].any())
        assert not bool(result.dt[row, tail:].any())
    if batch == 4:
        for name in ("positions", "velocities", "accelerations", "dt"):
            assert not bool(getattr(result, name)[2].any())
        torch.testing.assert_close(
            result.positions[3], torch.full_like(result.positions[3], 2.0)
        )
        assert result.duration[3] == 0 and not bool(result.velocities[3].any())


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "options,error",
    [
        ({"stop_at_waypoints": 1}, TypeError),
        (
            {
                "stop_at_waypoints": True,
                "sample_method": TrajectorySampleMethod.QUANTITY,
            },
            ValueError,
        ),
    ],
)
def test_stopped_waypoint_options_require_a_boolean_and_time_sampling(
    options, error
) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import ToppraPlanOptions

    with pytest.raises(error, match="stop_at_waypoints"):
        ToppraPlanOptions(**options)


@pytest.mark.no_sim
def test_stopped_waypoints_keep_waypoint_and_limit_gradients() -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    points = torch.tensor([[[0.0], [0.4], [1.0]]], requires_grad=True)
    velocity = torch.tensor(1.0, requires_grad=True)
    acceleration = torch.tensor(2.0, requires_grad=True)
    planner = object.__new__(ToppraPlanner)
    planner.robot = _UnboundedRobot()
    planner.device = torch.device("cpu")
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    result = planner.plan(
        [PlanState.from_qpos(points[:, k]) for k in range(3)],
        ToppraPlanOptions(
            stop_at_waypoints=True,
            sample_interval=0.047,
            constraints={"velocity": velocity, "acceleration": acceleration},
        ),
    )
    assert bool(result.success.all())
    loss = sum(
        getattr(result, name).square().mean()
        for name in ("positions", "velocities", "accelerations")
    )
    gradients = torch.autograd.grad(loss, (points, velocity, acceleration))
    assert all(
        bool(torch.isfinite(g).all()) and bool((g != 0).any()) for g in gradients
    )


@pytest.mark.no_sim
@pytest.mark.parametrize("stopped", [False, True])
def test_planner_rejects_joint_bound_overshoot_and_retains_candidate(
    stopped: bool,
) -> None:
    from embodichain.lab.sim.motion.planners.toppra_planner import (
        ToppraPlanner,
        ToppraPlannerCfg,
        ToppraPlanOptions,
    )
    from embodichain.lab.sim.motion.planners.utils import PlanState

    class BoundedRobot(_UnboundedRobot):
        control_parts = {"arm": [0]}

        def get_joint_ids(self, name):
            assert name == "arm"
            return [0]

        def get_qpos_limits(self, *, joint_ids, env_ids=None):
            # The request selects environments 2 then 0, with different bounds.
            limits = torch.tensor([[[-1.0, 1.0]], [[-1.0, 0.5]], [[-2.0, 2.0]]])
            rows = slice(None) if env_ids is None else list(env_ids)
            return limits[rows][:, joint_ids]

    planner = object.__new__(ToppraPlanner)
    planner.robot = BoundedRobot()
    planner.device = torch.device("cpu")
    planner.cfg = ToppraPlannerCfg(robot_uid="unused")
    planner._planning_env_ids = (2, 0)
    # Every input knot is inside [-1, 1]. The interpolating cubic has an
    # interior maximum above 1.1, so dynamic feasibility alone is insufficient.
    knots = torch.tensor([0.0, 0.99, 0.98, 0.0]).view(1, 4, 1).expand(2, -1, -1)
    result = planner.plan(
        [PlanState.from_qpos(knots[:, index]) for index in range(4)],
        ToppraPlanOptions(
            control_part="arm",
            constraints={"velocity": 1.0, "acceleration": 2.0},
            sample_method=TrajectorySampleMethod.TIME,
            sample_interval=0.02,
            stop_at_waypoints=stopped,
        ),
    )
    assert result.success.tolist() == [True, stopped]
    assert result.positions[0].abs().max() < 2.0
    if stopped:
        assert result.positions[1].abs().max() <= 1.0
        assert result.rejected_candidate is None
    else:
        candidate = result.rejected_candidate
        assert candidate is not None
        assert candidate.env_mask.tolist() == [False, True]
        assert candidate.positions[1, :, 0].max() > 1.1
        assert not candidate.positions.requires_grad
        assert not result.positions[1].any()
        assert not result.dt[1].any()
        assert not result.velocities[1].any()
        assert not result.accelerations[1].any()
        torch.testing.assert_close(result.positions[0], candidate.positions[0])


def test_retime_joint_paths_edge_cases_and_batched_cpu_dispatch(monkeypatch) -> None:
    """Retain live toppra_planner.retime_joint_paths validation and dtype promotion coverage."""
    from embodichain.lab.sim.motion.planners import toppra_planner as toppra_module
    from embodichain.lab.sim.motion.planners.toppra_planner import retime_joint_paths

    dofs = 7
    positions = torch.zeros(1, 4, dofs)
    limits = {"velocity": 1.0, "acceleration": 2.0}
    with pytest.raises(ValueError, match="TIME sampling"):
        retime_joint_paths(
            positions,
            constraints=limits,
            sample_method=TrajectorySampleMethod.TIME,
        )

    # B=1 path_lengths prefix slicing matches pre-sliced path.
    path = torch.zeros(1, 4, dofs, dtype=torch.float64)
    path[0, :, 0] = torch.tensor([0.0, 0.05, 0.1, 0.1])
    sliced = retime_joint_paths(
        path, constraints=limits, path_lengths=torch.tensor([3]), sample_interval=17
    )
    trimmed = retime_joint_paths(path[:, :3], constraints=limits, sample_interval=17)
    torch.testing.assert_close(sliced.positions, trimmed.positions)
    torch.testing.assert_close(sliced.dt, trimmed.dt)

    # Single-CPU bfloat16 and float16 promotion.
    bf_path = torch.zeros(1, 3, dofs)
    bf_path[0, :, 0] = torch.tensor([0.0, 0.125, 0.25])
    bf_limits = {
        "velocity": torch.ones(dofs, dtype=torch.bfloat16),
        "acceleration": torch.full((dofs,), 2.0, dtype=torch.bfloat16),
    }
    bf_ref = retime_joint_paths(
        bf_path,
        constraints={
            "velocity": torch.ones(dofs),
            "acceleration": torch.full((dofs,), 2.0),
        },
        sample_interval=17,
    )
    bf_res = retime_joint_paths(
        bf_path.to(torch.bfloat16), constraints=bf_limits, sample_interval=17
    )
    assert bf_res.success.tolist() == [True]
    torch.testing.assert_close(bf_res.positions, bf_ref.positions)

    f16_paths = torch.zeros(2, 6, dofs, dtype=torch.float16)
    f16_paths[:, :, 0] = torch.linspace(0.0, 1.0, 6, dtype=torch.float16)
    f16_res = retime_joint_paths(f16_paths, constraints=limits)
    assert f16_res.success.tolist() == [True, True]
    assert f16_res.positions.dtype == torch.float64

    # Batched CPU dispatch invokes _retime_toppra_warp once for the whole batch.
    batch_paths = torch.zeros(3, 6, dofs, dtype=torch.float64)
    batch_paths[:, :, 0] = torch.linspace(0.0, 1.0, 6)
    calls = []
    original = toppra_module._retime_toppra_warp
    monkeypatch.setattr(
        toppra_module,
        "_retime_toppra_warp",
        lambda *args, **kwargs: calls.append(args[0].shape)
        or original(*args, **kwargs),
    )
    batched = retime_joint_paths(batch_paths, constraints=limits)
    assert calls == [batch_paths.shape]
    assert bool(batched.success.all())
