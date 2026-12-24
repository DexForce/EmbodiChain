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


def test_three_carriers_share_one_load_and_exact_joint_target() -> None:
    """A post between two grippers blocks a beam, but leaves its endpoints free."""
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
        _Payload(name, "bar", "bar", name, "pad", (), ()) for name in ("a", "b", "c")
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
    world.limits = np.tile([-1.0, 1.0], (1, 6, 1))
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
    world._observed = {0: (np.zeros(6), np.zeros((2, 6)))}
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:3, 1, 3] = [-0.3, 0.0, 0.3]
    poses[4, :3, 3] = [0.15, 0.15, 0.0]
    world.snapshot = lambda rows: (poses[None], np.zeros((1, 6)))
    relation = HeldObjectState(
        semantics=ObjectSemantics(
            affordance=Affordance(), geometry={}, entity_id="bar"
        ),
        object_to_eef=torch.eye(4),
        grasp_xpos=torch.eye(4),
        env_mask=torch.tensor([True]),
    )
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

    assert world.grasp_intact(0, "bar")
    poses[3, 0, 3] += 0.025
    world.select(0, poses)
    assert not world.grasp_intact(0, "bar")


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
    _, projector = _internal_projector(load)
    # Translation and yaw are external loads. Equal-and-opposite wrist
    # forces with zero moment may be relieved without moving the bar.
    np.testing.assert_allclose(projector @ [1.0, 1.0, 1.0], 0.0, atol=1e-12)
    np.testing.assert_allclose(projector @ [-1.0, 0.0, 1.0], 0.0, atol=1e-12)
    np.testing.assert_allclose(projector @ [1.0, -2.0, 1.0], [1.0, -2.0, 1.0])
