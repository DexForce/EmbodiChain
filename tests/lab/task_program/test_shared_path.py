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

"""Closed-chain transport in a three-carriage Cartesian cell."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodichain.lab.sim.atomic_skills import (
    Affordance,
    HeldObjectState,
    ObjectSemantics,
    PlaceGoal,
    TaskState,
)
from embodichain.lab.sim.motion.motion_generator import MotionGenOptions
from embodichain.lab.task_program.integrations.simulation._avoidance import (
    _AvoidanceGenerator,
    _AvoidanceFactory,
)
from embodichain.lab.task_program.integrations.simulation._avoidance_world import (
    _Chain,
    _Payload,
    _World,
)
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError


def _bar_world(batch: int = 1) -> tuple[_World, np.ndarray, HeldObjectState]:
    pin = pytest.importorskip("pinocchio")
    coal = pytest.importorskip("coal")
    # Independent roots, identical joint names and a permuted group order.
    model = pin.Model()
    identity = pin.SE3.Identity()
    x = model.addJoint(0, pin.JointModelPX(), identity, "x")
    z = model.addJoint(x, pin.JointModelPZ(), identity, "z")
    frame = model.addFrame(pin.Frame("pad", z, 0, identity, pin.BODY))
    shapes = pin.GeometryModel()
    specs = [
        _Payload(name, "bar", "bar", name, "pad", (), ("post",))
        for name in ("a", "b", "c")
    ]
    world = object.__new__(_World)
    world.chains = [
        _Chain(
            model,
            model.createData(),
            shapes,
            shapes.createData(),
            np.arange(i, i + 2),
            0,
        )
        for i in (0, 2, 4)
    ]
    world.columns = np.arange(6)
    world.followers = np.array([], dtype=int)
    world.robots = {s.robot: None for s in specs}
    world.bodies = {"bar": None, "post": None}
    world.model = pin.GeometryModel()
    for name, size in (("bar", (0.04, 0.64, 0.04)), ("post", (0.04, 0.04, 0.10))):
        world.model.addGeometryObject(
            pin.GeometryObject(name, 0, identity, coal.Box(*size))
        )
    world.model.addCollisionPair(pin.CollisionPair(0, 1))
    world.data = world.model.createData()
    world.obstacles = [(3, 0, identity), (4, 1, identity)]
    world._payload_pairs = [(0, "bar", "post")]
    world.clearance = 0.001
    world.horizon = 0.0
    world._bindings = {s: (i, frame) for i, s in enumerate(specs)}
    world._contacts = {s: [] for s in specs}
    world.payloads = {(s.resource, s.entity): s for s in specs}
    world._held, world.phases, world._grasp_refs = {}, {}, {}
    world.grouped = False
    world.support_endpoints = {}
    world._observed = {
        i: (np.zeros(6), np.zeros((2, 6)), np.tile([-1.0, 1.0], (6, 1)))
        for i in range(batch)
    }
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:3, 1, 3] = [-0.3, 0.0, 0.3]
    poses[4, :3, 3] = [0.15, 0.15, 0.0]
    world.snapshot = lambda rows: (
        np.broadcast_to(poses, (len(rows), *poses.shape)),
        np.zeros((len(rows), 6)),
    )
    relation = HeldObjectState(
        semantics=ObjectSemantics(
            affordance=Affordance(), geometry={}, entity_id="bar"
        ),
        object_to_eef=torch.eye(4),
        grasp_xpos=torch.eye(4),
        env_mask=torch.tensor([True]),
    )
    return world, poses, relation


def test_three_carriers_share_one_load_and_exact_joint_target() -> None:
    """A post between two grippers blocks a beam, but leaves its endpoints free."""
    world, poses, relation = _bar_world()
    specs = tuple(world.payloads.values())
    task = TaskState(
        batch_size=1, device="cpu", held_objects={s.resource: relation for s in specs}
    )
    world.observe_holds(task, torch.tensor([0]))
    world.select(0, poses)
    assert len(world.carried) == 1
    assert not world.valid(np.tile([0.15, 0.0], 3))
    with pytest.raises(ParallelSafetyError, match="all carriers"):
        world.shared_body(np.arange(4))

    planner = object.__new__(_AvoidanceGenerator)
    planner.world = world
    planner.control_dt = 0.04
    planner._env_ids = (0,)
    planner.reservations = None
    planner.settings = _AvoidanceFactory(
        seed=1, max_extensions=12, step=0.1, resolution=0.01, clearance_m=0.001
    )
    planner.robot = SimpleNamespace(
        get_joint_ids=lambda name: [4, 5, 0, 1, 2, 3],
        get_qvel_limits=lambda name: torch.full((1, 6), 2.0),
    )
    options = MotionGenOptions(
        control_part="all", sample_count=60, interpolation_dt=0.04
    )
    targets = torch.zeros(1, 2, 6)
    targets[0, 1, ::2] = 0.3
    valid, path = planner._plan_joint_keyframes(targets, torch.tensor([True]), options)
    assert valid.item()
    torch.testing.assert_close(path[:, [0, -1]], targets)
    assert path[0, :, 1].max() > 0.07
    torch.testing.assert_close(path[:, :, 0:2], path[:, :, 2:4])
    torch.testing.assert_close(path[:, :, 0:2], path[:, :, 4:6])
    targets[0, 1, -1] = 0.01
    valid, path = planner._plan_joint_keyframes(targets, torch.tensor([True]), options)
    assert not valid.item() and not torch.count_nonzero(path)

    # A declared support may settle by 1 mm at a placement endpoint.
    # There is no exemption when the same contact occurs mid-transfer.
    world.support_endpoints = {(0, "bar"): np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])}
    world.phases = {0: {spec: "move" for spec in specs}}
    poses[4, 2, 3] = -0.069
    world.select(0, poses)
    assert not world.valid(np.tile([0.15, 0.0], 3))
    poses[4, 0, 3] = 0.3
    world.select(0, poses)
    assert world.valid(np.tile([0.3, 0.0], 3))
    assert world.grasp_intact(0, "bar")
    poses[3, 0, 3] += 0.025
    world.select(0, poses)
    assert not world.grasp_intact(0, "bar")


def test_place_avoidance_scopes_contacts_and_recovery_to_exclusive_rows() -> None:
    """Only an exclusive holder may release. Empty rows still run collision checks."""
    from dataclasses import replace
    from copy import copy
    from unittest.mock import patch

    rows = torch.tensor([2, 0, 1])
    world, _, relation = _bar_world(3)
    spec = world.payloads["a", "bar"]
    task = TaskState(
        batch_size=3,
        device="cpu",
        held_objects={
            "a": replace(relation, env_mask=torch.tensor([False, True, True])),
            "b": replace(relation, env_mask=torch.tensor([False, False, True])),
        },
    )
    context = SimpleNamespace(task=task, env_ids=rows, planning_mask=None)
    target = SimpleNamespace(joint_ids=(0, 1))
    endpoint = SimpleNamespace(task_state_key="a", require_target=lambda _: target)
    request = SimpleNamespace(
        skill_id="place",
        goal=PlaceGoal(torch.eye(4)),
        binding=SimpleNamespace(endpoint=lambda *_: endpoint),
    )
    planner = object.__new__(_AvoidanceGenerator)
    planner.world = world
    planner.settings = _AvoidanceFactory(
        seed=1, max_extensions=12, step=0.1, resolution=0.01, clearance_m=0.001
    )
    planner.control_dt = 0.04
    planner._env_ids = tuple(rows.tolist())
    planner.reservations = None
    planner.robot = SimpleNamespace(
        get_joint_ids=lambda part: [0, 1], get_qvel_limits=lambda name: torch.ones(3, 2)
    )
    planner._prepare_planning_context(context, request)
    assert world.phases == {0: {spec: "place"}}
    valid, _ = planner._plan_joint_keyframes(
        torch.zeros(3, 3, 2),
        torch.ones(3, dtype=torch.bool),
        MotionGenOptions(control_part="arm", sample_count=5, interpolation_dt=0.04),
    )
    assert valid.tolist() == [True, True, False]
    # Named arm planning narrows a shallow copy after a failed Cartesian
    # leg. The retained physical rows may be a permutation or a singleton.
    for selected, expected in (
        ((2, 0), [True, True]),
        ((0,), [True]),
        ((1, 2), [False, True]),
    ):
        scoped = copy(planner)
        scoped._env_ids = selected
        result, _ = scoped._plan_joint_keyframes(
            torch.zeros(len(selected), 3, 2),
            torch.ones(len(selected), dtype=torch.bool),
            MotionGenOptions(control_part="arm", sample_count=5, interpolation_dt=0.04),
        )
        assert result.tolist() == expected
    cmd = SimpleNamespace(
        target=target, payload=SimpleNamespace(positions=torch.zeros(3, 2))
    )
    plan = SimpleNamespace(
        skill_id="place",
        segments=[SimpleNamespace(start=0, stop=1, name="release")],
        expected_effects=SimpleNamespace(held_object_updates={"a": None}),
        commands=SimpleNamespace(frames=[SimpleNamespace(commands=[cmd])]),
    )
    with patch.object(world, "edge", wraps=world.edge) as check:
        conflicts, _ = planner._trajectory_conflicts(context, plan, 0, valid, request)
        assert not conflicts.any() and check.call_count == 2
    conflicts, _ = planner._trajectory_conflicts(
        context, plan, 0, torch.ones_like(valid), request
    )
    assert conflicts.tolist() == [False, False, True]
    assert world.phases == {0: {spec: "release"}}
    assert len(world._held[1]["bar"]) == 2
    with pytest.raises(ParallelSafetyError, match="single carrier"):
        world.grasp_phase("a", None, "release", rows[2:])


def test_one_teleport_preserves_another_obstacles_prediction() -> None:
    pytest.importorskip("pinocchio")
    world = object.__new__(_World)
    world.sim = SimpleNamespace(sim_config=SimpleNamespace(physics_dt=0.01))
    world.bodies = {k: SimpleNamespace(body_type="kinematic") for k in ("a", "b")}
    world._history, world._observed = {}, {}
    poses = np.tile(np.eye(4), (2, 1, 1))
    for tick, jump in ((0, False), (1, False), (2, False), (2, True), (3, True)):
        world.sim.physics_step_index = tick
        poses[:, 0, 3] = tick * 0.01
        poses[1, 1, 3] = float(jump)
        velocity = np.zeros((2, 6))
        world._estimate_kinematic(0, poses, velocity)
        if tick >= 2:
            assert velocity[0, 0] == pytest.approx(1.0)
        if jump:
            assert not velocity[1].any()
        world._observed[0] = None, velocity, None


def test_bounded_gravity_sharing_and_internal_wrench() -> None:
    """A weak middle pad saturates. The other two share its missing load."""
    from dataclasses import replace
    from embodichain.lab.sim.atomic_skills.primitives._team_transport import (
        _Carrier,
        _LoadSharing,
    )
    from embodichain.lab.task_program.integrations.simulation._grip_control import (
        _allocate,
        _internal_projector,
    )

    carriers = []
    for x in (-0.4, 0.0, 0.4):
        pose = np.eye(4)
        pose[0, 3] = x
        carriers.append(
            _Carrier(tuple(pose.flat), 0.025, 500.0, 10.0, 2.0 if x == 0 else 1.0)
        )
    load = _LoadSharing(
        tuple(carriers), (0.0, 0.0, 0.0), friction=0.5, reserve=1.0, preload_n=1.0
    )
    np.testing.assert_allclose(_allocate(load, 8.0), [2.0, 4.0, 2.0])
    np.testing.assert_allclose(
        _allocate(load, 8.0, np.array([8.0, 2.0, 8.0])), [3.5, 1.0, 3.5]
    )
    assert _allocate(load, 30.0) is None
    assert _allocate(replace(load, com_m=(0.6, 0.0, 0.0)), 8.0) is None
    assert _allocate(replace(load, com_m=(0.0, 0.2, 0.0)), 8.0) is None
    raised = replace(load, com_m=(0.0, 0.0, -0.1))
    assert _allocate(raised, 3.0) is not None
    assert _allocate(raised, 3.0, vertical=np.array([0.0, 0.5, np.sqrt(0.75)])) is None
    _, projector = _internal_projector(load)
    # Translation and yaw are external loads. Equal-and-opposite wrist
    # forces with zero moment may be relieved without moving the bar.
    np.testing.assert_allclose(projector @ [1.0, 1.0, 1.0], 0.0, atol=1e-12)
    np.testing.assert_allclose(projector @ [-1.0, 0.0, 1.0], 0.0, atol=1e-12)
    np.testing.assert_allclose(projector @ [1.0, -2.0, 1.0], [1.0, -2.0, 1.0])


def test_stroke_limits_apply_per_row_during_acceleration() -> None:
    from embodichain.lab.task_program.integrations.simulation._grip_control import (
        _GripControl,
    )

    grip = object.__new__(_GripControl)
    grip.load = SimpleNamespace(com_m=(0.0, 0.0, 0.0), friction=0.5)
    grip.wrench = None
    grip.control_dt = 0.04
    grip.gravity = np.array([0.0, 0.0, -10.0])
    grip.support_kg = np.full((2, 3), 0.1)
    grip.support_center = np.zeros((2, 3))
    grip.axes = np.tile([0.0, 1.0, 0.0], (3, 1))
    grip.nominal_n = np.full((2, 3), 2.0)
    grip.maximum_n = np.array([[2.0] * 3, [3.0] * 3])
    poses = np.tile(np.eye(4), (3, 1, 1))
    assert grip.supports_path(0, poses, start=0)
    poses[:, 1, 3] = [0.0, 0.0016, 0.0032]
    assert not grip.supports_path(0, poses, start=0)
    assert grip.supports_path(1, poses, start=0)
    grip.support_center[1, 0] = 0.001
    assert not grip.supports_path(1, poses, start=0)


def test_vertical_jaws_support_weight_through_normal_forces() -> None:
    """An upward jaw axis should need no tangential force to support gravity."""
    from embodichain.lab.sim.atomic_skills.primitives._team_transport import (
        _Carrier,
        _LoadSharing,
    )
    from embodichain.lab.task_program.integrations.simulation._wrench_control import (
        _WrenchControl,
    )

    carriers = []
    for x in (-0.4, 0.0, 0.4):
        pose = np.eye(4)
        pose[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
        pose[0, 3] = x
        carriers.append(
            _Carrier(tuple(pose.flat), 0.025, 500.0, 3.0, 1.0, (0.002, 0.025, 0.002))
        )
    load = _LoadSharing(
        tuple(carriers), (0.0, 0.0, 0.0), friction=0.1, reserve=1.0, preload_n=1.0
    )
    body = SimpleNamespace(
        body_data=SimpleNamespace(
            com_pose=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        ),
        get_inertia=lambda: torch.tensor([[0.01, 0.02, 0.03]]),
        get_local_pose=lambda matrix: torch.eye(4)[None],
    )
    control = _WrenchControl(
        load,
        body,
        torch.tensor([0]),
        [0.3],
        np.full((1, 3), 3.0),
        np.array([0.0, 0.0, -10.0]),
        0.04,
    )
    assert control.valid[0]
    np.testing.assert_allclose(control.support, 1.0, atol=1e-6)
    assert control.required_normal.abs().max() < 1e-6


def test_rotating_payload_inertia_and_bounded_patch_allocation() -> None:
    """An asymmetric load needs gyroscopic torque even at constant speed."""
    from scipy.spatial.transform import Rotation
    from embodichain.compute.geometry._grasp_wrench import _PatchGrasp, _demand

    dt = 0.05
    poses = np.tile(np.eye(4), (3, 1, 1))
    omega = np.array([1.0, 2.0, 0.0])
    alpha = 0.4 * omega
    t = np.array([-dt, 0.0, dt])[:, None]
    poses[:, :3, :3] = Rotation.from_rotvec(t * omega + 0.5 * t**2 * alpha).as_matrix()
    poses[:, 0, 3] = t.ravel() ** 2
    inertia = np.diag([0.02, 0.03, 0.04])
    required = _demand(
        poses, dt, 0.5, np.zeros(3), inertia, np.array([0.0, 0.0, -10.0])
    )
    np.testing.assert_allclose(
        required[1], [1.0, 0.0, 5.0, 0.008, 0.024, 0.02], atol=1e-10
    )
    frames = np.tile(np.eye(4), (3, 1, 1))
    frames[:, 0, 3] = [-0.4, 0, 0.4]
    model = _PatchGrasp(
        frames,
        np.tile([0.002, 0.025, 0.002], (3, 1)),
        np.array([1.0, 2.0, 1.0]),
        np.zeros(3),
        0.5,
        1.0,
        1.0,
    )
    gravity = np.array([[0.0, 0.0, 8.0, 0.0, 0.0, 0.0]])
    weak = model.allocate(gravity, np.array([8.0, 2.0, 8.0]))
    np.testing.assert_allclose(weak[0, :, :, 2].sum(1), [3.5, 1.0, 3.5], atol=1e-6)
    # Independent wrench sum at the COM, including each finite pad moment.
    caps = np.full(3, 8.0)
    applied = model.allocate(required[1:2], caps, np.full(3, 5.0))[0]
    f, m = applied[..., :3], applied[..., 3:]
    np.testing.assert_allclose(f.sum((0, 1)), required[1, :3], atol=1e-8)
    total_m = (m + np.cross(model.centers, f)).sum((0, 1))
    np.testing.assert_allclose(total_m, required[1, 3:], atol=1e-8)
    assert np.any(np.abs(m) > 1e-8)
    assert np.all(
        np.linalg.norm(f[..., [0, 2]], axis=-1) <= 0.5 * np.abs(f[..., 1]) + 1e-7
    )
    impossible = gravity.copy()
    impossible[0, 3] = 12.0
    assert model.allocate(impossible, caps, np.full(3, 5.0)) is None
    error = np.arange(18, dtype=float).reshape(1, 3, 6) / 10.0
    internal = model.internal(error)[0]
    np.testing.assert_allclose(internal[:, :3].sum(0), 0.0, atol=1e-10)
    np.testing.assert_allclose(
        (internal[:, 3:] + np.cross(frames[:, :3, 3], internal[:, :3])).sum(0),
        0.0,
        atol=1e-10,
    )
    np.testing.assert_allclose(model.internal(internal), internal, atol=1e-10)


def test_pad_friction_pair_moment_and_missing_measurement() -> None:
    """An opposing shear couple vanishes if contacts are reduced too early."""
    from tensordict import TensorDict
    from embodichain.lab.sim.sensors.contact._pad_resultants import _pad_resultants

    data = TensorDict(
        {
            "user_ids": torch.tensor([[[8, 2], [2, 8], [8, 7]]] * 2),
            "position": torch.tensor(
                [[[3.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]] * 2
            ),
            "normal": torch.tensor(
                [[[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]] * 2
            ),
            "friction": torch.tensor(
                [[[0.0, 0.02, 0.0], [0.0, 0.02, 0.0], [float("nan"), 0.0, 0.0]]] * 2
            ),
            "impulse": torch.tensor([[0.04, 0.04, 0.0]] * 2),
            "is_valid": torch.ones((2, 3), dtype=torch.bool),
            "impulse_valid": torch.ones((2, 3), dtype=torch.bool),
            "friction_valid": torch.tensor([[True, False, False], [True, True, False]]),
        },
        batch_size=[2, 3],
    )
    result, lost = _pad_resultants(
        data,
        torch.tensor([1, 0]),
        torch.tensor([[8], [8]]),
        torch.tensor([[[2, 3]], [[2, 3]]]),
        torch.tensor([[2.0, 0.0, 0.0]] * 2),
        0.01,
    )
    assert lost.tolist() == [False, True]
    torch.testing.assert_close(
        result[0, 0, 0],
        torch.tensor([8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 4.0]),
    )
    assert not result[:, :, 1].any()
