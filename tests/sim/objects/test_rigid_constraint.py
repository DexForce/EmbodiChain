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

"""Tests for the RigidConstraint sim-layer wrapper and its config."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from unittest.mock import MagicMock

from dataclasses import MISSING

from embodichain.lab.sim.cfg import BodyRefCfg, RigidConstraintCfg
from embodichain.lab.sim.physics import DefaultPhysicsBackend
from embodichain.lab.sim.objects.constraint import RigidConstraint
from embodichain.lab.sim.sim_manager import SimulationManager

pytestmark = pytest.mark.no_sim


def test_rigid_constraint_cfg_defaults():
    """RigidConstraintCfg requires name + both object uids; frames default None."""
    cfg = RigidConstraintCfg(
        name="weld",
        rigid_object_a_uid="cube",
        rigid_object_b_uid="block",
    )
    assert cfg.name == "weld"
    assert cfg.rigid_object_a_uid == "cube"
    assert cfg.rigid_object_b_uid == "block"
    assert cfg.local_frame_a is None
    assert cfg.local_frame_b is None
    assert cfg.constraint_type == "fixed"


def test_rigid_constraint_cfg_required_fields_are_missing():
    """Required fields default to the MISSING sentinel."""
    assert RigidConstraintCfg.__dataclass_fields__["name"].default is MISSING
    assert (
        RigidConstraintCfg.__dataclass_fields__["rigid_object_a_uid"].default is MISSING
    )
    assert (
        RigidConstraintCfg.__dataclass_fields__["rigid_object_b_uid"].default is MISSING
    )


def test_rigid_constraint_cfg_accepts_frames():
    """Local frames accept 4x4 numpy arrays."""
    frame = np.eye(4, dtype=np.float32)
    cfg = RigidConstraintCfg(
        name="weld",
        rigid_object_a_uid="cube",
        rigid_object_b_uid="block",
        local_frame_a=frame,
        local_frame_b=frame,
    )
    np.testing.assert_allclose(cfg.local_frame_a, frame)


def _make_handle(name="weld_0", rel_z=0.0, valid=True):
    """Build a mock dexsim constraint handle."""
    h = MagicMock()
    h.get_name.return_value = name
    h.is_valid.return_value = valid
    rel = np.eye(4, dtype=np.float32)
    rel[2, 3] = rel_z
    h.get_relative_transform.return_value = rel
    h.get_local_pose.return_value = np.eye(4, dtype=np.float32)
    return h


def _make_rigid_object(uid="cube", num_envs=4):
    """Build a mock RigidObject with a per-arena entity list."""
    obj = MagicMock()
    obj.uid = uid
    obj.num_instances = num_envs
    obj._entities = [MagicMock() for _ in range(num_envs)]
    return obj


def test_rigid_constraint_num_envs_and_init():
    """RigidConstraint exposes num_envs and stores handles + object refs."""
    cfg = RigidConstraintCfg(
        name="weld",
        rigid_object_a_uid="cube",
        rigid_object_b_uid="block",
    )
    handles = [_make_handle("weld_0"), None, _make_handle("weld_2"), None]
    obj_a = _make_rigid_object("cube", 4)
    obj_b = _make_rigid_object("block", 4)

    constraint = RigidConstraint(
        cfg=cfg,
        constraint_handles=handles,
        rigid_object_a=obj_a,
        rigid_object_b=obj_b,
        device=torch.device("cpu"),
    )
    assert constraint.num_envs == 4
    assert constraint.rigid_object_a is obj_a
    assert constraint.rigid_object_b is obj_b
    assert len(constraint.constraint_handles) == 4


def test_rigid_constraint_get_name_single_and_multi_env():
    """Single env keeps the base name; multi env appends the arena index."""
    cfg_single = RigidConstraintCfg(
        name="weld",
        rigid_object_a_uid="cube",
        rigid_object_b_uid="block",
    )
    c_single = RigidConstraint(
        cfg_single,
        [_make_handle("weld")],
        MagicMock(),
        MagicMock(),
        torch.device("cpu"),
    )
    assert c_single.get_name(0) == "weld"

    cfg_multi = RigidConstraintCfg(
        name="weld",
        rigid_object_a_uid="cube",
        rigid_object_b_uid="block",
    )
    handles = [_make_handle("weld_0"), _make_handle("weld_1")]
    c_multi = RigidConstraint(
        cfg_multi, handles, MagicMock(), MagicMock(), torch.device("cpu")
    )
    assert c_multi.get_name(0) == "weld_0"
    assert c_multi.get_name(1) == "weld_1"


def test_rigid_constraint_get_relative_transform_skips_none():
    """get_relative_transform skips None handles and only returns for active envs."""
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="a", rigid_object_b_uid="b"
    )
    handles = [
        _make_handle("weld_0", rel_z=0.1),
        None,
        _make_handle("weld_2", rel_z=0.2),
        None,
    ]
    constraint = RigidConstraint(
        cfg, handles, MagicMock(), MagicMock(), torch.device("cpu")
    )

    # default: all env_ids, skips None
    transforms = constraint.get_relative_transform()
    assert len(transforms) == 2
    assert transforms[0][2, 3] == pytest.approx(0.1)
    assert transforms[1][2, 3] == pytest.approx(0.2)

    # explicit subset including a None handle is skipped
    transforms_subset = constraint.get_relative_transform(env_ids=[1, 2])
    assert len(transforms_subset) == 1
    assert transforms_subset[0][2, 3] == pytest.approx(0.2)


def test_rigid_constraint_is_valid():
    """is_valid reports per-env validity, skipping None handles."""
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="a", rigid_object_b_uid="b"
    )
    handles = [_make_handle(valid=True), None, _make_handle(valid=False), None]
    constraint = RigidConstraint(
        cfg, handles, MagicMock(), MagicMock(), torch.device("cpu")
    )
    assert constraint.is_valid() == [True, False]


def test_rigid_constraint_destroy_calls_arena_remove_per_env():
    """destroy calls arena.remove_constraint for each active handle in env_ids."""
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="a", rigid_object_b_uid="b"
    )
    handles = [
        _make_handle("weld_0"),
        None,
        _make_handle("weld_2"),
        _make_handle("weld_3"),
    ]
    constraint = RigidConstraint(
        cfg, handles, MagicMock(), MagicMock(), torch.device("cpu")
    )

    arenas = [MagicMock() for _ in range(4)]
    arena_resolver = lambda i: arenas[i]

    constraint.destroy(env_ids=[0, 2], arena_resolver=arena_resolver)
    arenas[0].remove_constraint.assert_called_once_with("weld_0")
    arenas[2].remove_constraint.assert_called_once_with("weld_2")
    arenas[1].remove_constraint.assert_not_called()
    arenas[3].remove_constraint.assert_not_called()
    # cleared handles become None
    assert constraint.constraint_handles[0] is None
    assert constraint.constraint_handles[2] is None
    assert constraint.constraint_handles[3] is not None  # not in env_ids


def test_rigid_constraint_destroy_all_returns_all_cleared():
    """destroy with env_ids=None clears every active handle."""
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="a", rigid_object_b_uid="b"
    )
    handles = [_make_handle("weld_0"), None, _make_handle("weld_2"), None]
    constraint = RigidConstraint(
        cfg, handles, MagicMock(), MagicMock(), torch.device("cpu")
    )
    arenas = [MagicMock() for _ in range(4)]
    constraint.destroy(env_ids=None, arena_resolver=lambda i: arenas[i])
    assert all(h is None for h in constraint.constraint_handles)


class MockArena:
    """Mock dexsim arena that records created constraints."""

    def __init__(self, fail_indices=None):
        self.created = []  # list of (name, actor0, actor1, frame_a, frame_b)
        self.removed = []  # list of names
        self.fail_indices = set(fail_indices or [])

    def create_fixed_constraint(self, name, actor0, actor1, local_frame0, local_frame1):
        self.created.append((name, actor0, actor1, local_frame0, local_frame1))
        if len(self.created) - 1 in self.fail_indices:
            return None
        h = MagicMock()
        h.get_name.return_value = name
        h.is_valid.return_value = True
        h.get_relative_transform.return_value = np.eye(4, dtype=np.float32)
        return h

    def create_fixed_constraint_bodies(
        self, name, body0, body1, local_frame0, local_frame1
    ):
        return self.create_fixed_constraint(
            name, body0, body1, local_frame0, local_frame1
        )

    def remove_constraint(self, name):
        self.removed.append(name)


class _RigidConstraintTestSim:
    """A SimulationManager stand-in exposing only the constraint registry path.

    We avoid constructing a real dexsim World (which needs a GPU/window). Instead
    we drive create_rigid_constraint by giving it a fake `self` with the
    attributes the method touches: _rigid_objects, _arenas/_env, num_envs, device.
    """

    def __init__(self, num_envs=4, arenas=None):
        from embodichain.lab.sim import SimulationManagerCfg

        self.sim_config = SimulationManagerCfg()
        self._lights = {}
        self._sensors = {}
        self._robots = {}
        self._rigid_objects = {}
        self._rigid_object_groups = {}
        self._deformable_objects = {}
        self._fluid_objects = {}
        self._articulations = {}
        self._constraints = {}
        self.physics = DefaultPhysicsBackend(self)
        self._closed = False
        self._spawn_scene = MagicMock()
        self._spawn_scene.builder.is_finalized = False
        self.device = torch.device("cpu")
        if num_envs == 1:
            self._arenas = []
            self._env = arenas[0] if arenas else MockArena()
        else:
            self._arenas = arenas or [MockArena() for _ in range(num_envs)]
            self._env = None

    @property
    def num_envs(self):
        return len(self._arenas) if self._arenas else 1

    def get_env(self, arena_index=-1):
        if arena_index >= 0 and self._arenas:
            return self._arenas[arena_index]
        return self._env

    def prepare(self) -> None:
        self._spawn_scene.builder.is_finalized = True
        for constraint in self._constraints.values():
            constraint._bind(0)

    _require_open = SimulationManager._require_open
    _register_rigid_constraint = SimulationManager._register_rigid_constraint
    add_rigid_constraint = SimulationManager.add_rigid_constraint
    declare_rigid_constraint = SimulationManager.declare_rigid_constraint
    delete_rigid_constraint = SimulationManager.delete_rigid_constraint
    rigid_constraints = SimulationManager.rigid_constraints
    # bind the real method under test
    create_rigid_constraint = SimulationManager.create_rigid_constraint
    remove_rigid_constraint = SimulationManager.remove_rigid_constraint
    get_rigid_constraint = SimulationManager.get_rigid_constraint
    get_rigid_constraint_uid_list = SimulationManager.get_rigid_constraint_uid_list
    _normalize_env_ids = staticmethod(SimulationManager._normalize_env_ids)
    asset_uids = SimulationManager.asset_uids


def _register_object(sim, uid, num_envs, z=0.0):
    """Register a mock RigidObject.

    ``get_local_pose`` returns a real ``(num_envs, 4, 4)`` tensor so the
    constraint's default ``local_frame_b`` computation (which reads both
    objects' current poses) works under the mock. ``z`` sets the per-env
    translation so two objects can be placed at different heights.
    """
    obj = MagicMock()
    obj.uid = uid
    obj.num_instances = num_envs
    obj._entities = [MagicMock(name=f"{uid}_{i}") for i in range(num_envs)]
    pose = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1, 1)
    pose[:, 2, 3] = z
    obj.get_local_pose.return_value = pose
    sim._rigid_objects[uid] = obj
    return obj


def test_create_rigid_constraint_resolves_both_objects_all_envs():
    """create builds one handle per arena and stores a RigidConstraint."""
    sim = _RigidConstraintTestSim(num_envs=4)
    _register_object(sim, "cube", 4)
    _register_object(sim, "block", 4)

    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    constraint = sim.create_rigid_constraint(cfg)

    assert cfg.name in sim._constraints
    assert constraint.num_envs == 4
    assert all(h is not None for h in constraint.constraint_handles)
    # each arena got exactly one create call with the right actors
    for i, arena in enumerate(sim._arenas):
        assert arena.created[0][0] == f"weld_{i}"
        assert arena.created[0][1] is sim._rigid_objects["cube"]._entities[i]
        assert arena.created[0][2] is sim._rigid_objects["block"]._entities[i]


def test_create_rigid_constraint_resolves_spawned_native_actors():
    """Spawn-bound objects pass their native actors to the arena constraint API."""
    sim = _RigidConstraintTestSim(num_envs=1, arenas=[MockArena()])
    cube = _register_object(sim, "cube", 1)
    block = _register_object(sim, "block", 1)
    native_cube = object()
    native_block = object()
    cube.is_spawn_bound = True
    block.is_spawn_bound = True
    cube._entities[0].native.return_value = native_cube
    block._entities[0].native.return_value = native_block

    sim.create_rigid_constraint(
        RigidConstraintCfg(
            name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
        )
    )

    _, actor_a, actor_b, _, _ = sim._env.created[0]
    assert actor_a is native_cube
    assert actor_b is native_block


def test_asset_uids_excludes_constraint_names():
    """Constraint registry names are not exposed as generic scene assets."""
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "cube", 2)
    _register_object(sim, "block", 2)
    sim.create_rigid_constraint(
        RigidConstraintCfg(
            name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
        )
    )

    assert "cube" in sim.asset_uids
    assert "block" in sim.asset_uids
    assert "weld" not in sim.asset_uids


def test_create_rigid_constraint_single_env_uses_global_env():
    """Single-env create routes through the global env and keeps the base name."""
    arena = MockArena()
    sim = _RigidConstraintTestSim(num_envs=1, arenas=[arena])
    _register_object(sim, "cube", 1)
    _register_object(sim, "block", 1)

    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    constraint = sim.create_rigid_constraint(cfg)
    assert constraint.constraint_handles[0] is not None
    assert arena.created[0][0] == "weld"  # base name, no suffix


def test_create_rigid_constraint_subset_env_ids():
    """env_ids subset populates only those arenas; others stay None."""
    sim = _RigidConstraintTestSim(num_envs=4)
    _register_object(sim, "cube", 4)
    _register_object(sim, "block", 4)

    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    constraint = sim.create_rigid_constraint(cfg, env_ids=[0, 2])
    assert constraint.constraint_handles[0] is not None
    assert constraint.constraint_handles[1] is None
    assert constraint.constraint_handles[2] is not None
    assert constraint.constraint_handles[3] is None
    # only arenas 0 and 2 got a create call
    assert len(sim._arenas[0].created) == 1
    assert len(sim._arenas[1].created) == 0
    assert len(sim._arenas[2].created) == 1
    assert len(sim._arenas[3].created) == 0


def test_create_rigid_constraint_missing_object_raises():
    """A missing object uid raises (log_error raises RuntimeError by default)."""
    sim = _RigidConstraintTestSim(num_envs=4)
    _register_object(sim, "cube", 4)
    # block not registered
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    with pytest.raises(RuntimeError):
        sim.create_rigid_constraint(cfg)


def test_create_rigid_constraint_duplicate_name_raises():
    """A duplicate base name raises."""
    sim = _RigidConstraintTestSim(num_envs=4)
    _register_object(sim, "cube", 4)
    _register_object(sim, "block", 4)
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    sim.create_rigid_constraint(cfg)
    with pytest.raises(RuntimeError):
        sim.create_rigid_constraint(cfg)


def test_create_rigid_constraint_failed_handle_raises():
    """If dexsim returns None for a handle, log_error raises."""
    sim = _RigidConstraintTestSim(
        num_envs=2, arenas=[MockArena(fail_indices=[0]), MockArena()]
    )
    _register_object(sim, "cube", 2)
    _register_object(sim, "block", 2)
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    with pytest.raises(RuntimeError):
        sim.create_rigid_constraint(cfg)


def test_create_rigid_constraint_failure_rolls_back_prior_envs():
    """A later create failure removes earlier per-arena constraints."""
    sim = _RigidConstraintTestSim(
        num_envs=2, arenas=[MockArena(), MockArena(fail_indices=[0])]
    )
    _register_object(sim, "cube", 2)
    _register_object(sim, "block", 2)
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )

    with pytest.raises(RuntimeError):
        sim.create_rigid_constraint(cfg)

    assert "weld_0" in sim._arenas[0].removed
    assert "weld" not in sim.rigid_constraints


def test_shared_and_per_arena_frames_follow_selected_environment_order():
    sim = _RigidConstraintTestSim(num_envs=3)
    _register_object(sim, "a", 3)
    _register_object(sim, "b", 3)
    a = np.eye(4, dtype=np.float32)
    a[1, 3] = 0.25
    b = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    b[:, 0, 3] = [1, 2, 3]
    cfg = RigidConstraintCfg("weld", "a", "b", local_frame_a=a, local_frame_b=b)
    with pytest.raises(ValueError, match="frames"):
        sim.add_rigid_constraint(cfg.replace(local_frame_b=b[:2]))
    with pytest.raises(ValueError, match="rigid transforms"):
        sim.add_rigid_constraint(cfg.replace(local_frame_a=2 * a))
    assert not sim.rigid_constraints
    weld = sim.create_rigid_constraint(cfg, [2, 0])
    for i in (2, 0):
        np.testing.assert_allclose(sim._arenas[i].created[0][3], a)
        np.testing.assert_allclose(sim._arenas[i].created[0][4], b[i])
    np.testing.assert_allclose(weld.get_local_pose(1, [2, 0]), b[[2, 0]])
    assert sim._arenas[1].created == []


def test_normalize_env_ids_handles_tensor_and_none():
    """_normalize_env_ids accepts None / tensor / sequence and returns list[int]."""
    assert SimulationManager._normalize_env_ids(None, 3) == [0, 1, 2]
    assert SimulationManager._normalize_env_ids(torch.tensor([0, 2]), 4) == [0, 2]
    assert SimulationManager._normalize_env_ids([1, 3], 4) == [1, 3]
    out = SimulationManager._normalize_env_ids(torch.tensor([0, 1, 2]), 3)
    assert isinstance(out, list)
    assert all(isinstance(i, int) for i in out)


def test_create_rigid_constraint_accepts_tensor_env_ids():
    """A tensor env_ids (as passed by EventManager) yields clean per-arena names.

    Regression for the type-contract mismatch between the functor (which
    forwards a torch.Tensor) and the sim API. The per-arena dexsim name must be
    ``"weld_0"`` (not a tensor stringification) so create and remove agree.
    """
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "cube", 2, z=1.4)
    _register_object(sim, "block", 2, z=1.2)

    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    sim.create_rigid_constraint(cfg, env_ids=torch.tensor([0, 1]))
    for i, arena in enumerate(sim._arenas):
        assert arena.created[0][0] == f"weld_{i}"  # clean name, no tensor string

    # removal via tensor env_ids must reach the same dexsim name
    sim.remove_rigid_constraint("weld", env_ids=torch.tensor([0]))
    assert "weld_0" in sim._arenas[0].removed
    assert sim._arenas[1].removed == []  # env 1 still attached


def test_remove_rigid_constraint_all_envs():
    """remove with env_ids=None clears every arena and drops the registry entry."""
    sim = _RigidConstraintTestSim(num_envs=4)
    _register_object(sim, "cube", 4)
    _register_object(sim, "block", 4)
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    sim.create_rigid_constraint(cfg)

    removed = sim.remove_rigid_constraint("weld")
    assert removed is True
    assert "weld" not in sim.get_rigid_constraint_uid_list()
    # each arena got remove_constraint with its per-env name
    for i, arena in enumerate(sim._arenas):
        assert f"weld_{i}" in arena.removed


def test_remove_rigid_constraint_subset_keeps_others():
    """remove with a subset env_ids clears only those arenas; registry kept."""
    sim = _RigidConstraintTestSim(num_envs=4)
    _register_object(sim, "cube", 4)
    _register_object(sim, "block", 4)
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    sim.create_rigid_constraint(cfg)

    removed = sim.remove_rigid_constraint("weld", env_ids=[0, 2])
    assert removed is True
    # still in registry because envs 1,3 remain active
    assert "weld" in sim._constraints
    assert sim._constraints["weld"].constraint_handles[0] is None
    assert sim._constraints["weld"].constraint_handles[1] is not None
    assert sim._constraints["weld"].constraint_handles[2] is None
    assert sim._constraints["weld"].constraint_handles[3] is not None
    assert "weld_0" in sim._arenas[0].removed
    assert "weld_2" in sim._arenas[2].removed
    assert sim._arenas[1].removed == []

    # Reuse the same batch without disturbing arenas that never detached.
    weld = sim.get_rigid_constraint("weld")
    retained = weld.constraint_handles[1]
    assert sim.create_rigid_constraint(cfg, env_ids=[2, 0]) is weld
    assert weld.constraint_handles[1] is retained
    assert weld.is_valid() == [True] * 4


def test_remove_rigid_constraint_unknown_name_warns_false():
    """remove on an unknown name returns False without raising."""
    sim = _RigidConstraintTestSim(num_envs=4)
    removed = sim.remove_rigid_constraint("nope")
    assert removed is False


def test_get_rigid_constraint_and_uid_list():
    """get returns the constraint; uid list lists all registered names."""
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "cube", 2)
    _register_object(sim, "block", 2)
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    sim.create_rigid_constraint(cfg)
    assert sim.get_rigid_constraint("weld") is not None
    assert sim.get_rigid_constraint("nope") is None
    assert sim.get_rigid_constraint_uid_list() == ["weld"]


def test_partial_remove_then_all_keeps_a_dormant_batch():
    """The last release hides a batch from active lookups while retaining its pair."""
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "cube", 2)
    _register_object(sim, "block", 2)
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube", rigid_object_b_uid="block"
    )
    weld = sim.create_rigid_constraint(cfg)
    sim.remove_rigid_constraint("weld", env_ids=[0])
    assert sim.get_rigid_constraint("weld") is weld
    sim.remove_rigid_constraint("weld", env_ids=[1])
    assert "weld" not in sim.get_rigid_constraint_uid_list()
    assert sim.rigid_constraints["weld"] is weld


def test_create_rigid_constraint_default_frame_b_preserves_relative_pose():
    """With local_frame_b=None, frame_b = inv(pose_B) @ pose_A (preserves offset).

    cube_a at z=1.4, cube_b at z=1.2 -> B is 0.2 below A. The computed
    local_frame_b must translate +0.2 in z (A's pose relative to B) so the
    constraint welds the cubes at their current relative pose instead of
    pulling their origins together.
    """
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "cube_a", 2, z=1.4)
    _register_object(sim, "cube_b", 2, z=1.2)

    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="cube_a", rigid_object_b_uid="cube_b"
    )
    sim.create_rigid_constraint(cfg)

    for i, arena in enumerate(sim._arenas):
        # arena.created[0] = (name, actor0, actor1, frame_a, frame_b)
        frame_a = arena.created[0][3]
        frame_b = arena.created[0][4]
        # frame_a defaults to identity
        np.testing.assert_allclose(frame_a, np.eye(4), atol=1e-6)
        # frame_b = inv(pose_B) @ pose_A = translate(0, 0, +0.2)
        np.testing.assert_allclose(frame_b[:3, 3], [0.0, 0.0, 0.2], atol=1e-5)


def test_create_rigid_constraint_explicit_frame_b_used_verbatim():
    """An explicit local_frame_b is broadcast verbatim (no pose computation)."""
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "cube_a", 2, z=1.4)
    _register_object(sim, "cube_b", 2, z=1.2)

    explicit = np.eye(4, dtype=np.float32)
    explicit[0, 3] = 0.125
    cfg = RigidConstraintCfg(
        name="weld",
        rigid_object_a_uid="cube_a",
        rigid_object_b_uid="cube_b",
        local_frame_b=explicit,
    )
    sim.create_rigid_constraint(cfg)
    for arena in sim._arenas:
        frame_b = arena.created[0][4]
        np.testing.assert_allclose(frame_b, explicit)


def test_declared_batch_keeps_configured_frames_and_owns_native_cleanup():
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "a", 2)
    b = _register_object(sim, "b", 2, z=0.3)
    weld = sim.add_rigid_constraint(
        RigidConstraintCfg(uid="grasp", body_a=BodyRefCfg("a"), body_b=BodyRefCfg("b"))
    )
    sim.prepare()
    b.get_local_pose.return_value[1, 2, 3] = 0.8
    weld.attach([1])
    np.testing.assert_allclose(weld.get_local_pose(1)[0][2, 3], -0.8, atol=1e-6)
    weld.detach([1])
    weld.enable([1])
    np.testing.assert_allclose(weld.get_local_pose(1)[0][2, 3], -0.3, atol=1e-6)
    weld.reset([1])
    assert weld.data.active.tolist() == [False, False]
    assert sim.rigid_constraints["grasp"] is weld
    weld.attach([0])
    weld.destroy()
    assert sim.get_rigid_constraint("grasp", include_inactive=True) is None
    assert sim._arenas[0].removed == ["grasp_0"]
    assert sim._arenas[1].removed == ["grasp_1", "grasp_1"]
    with pytest.raises(RuntimeError, match="prepared scene"):
        weld.attach()


def test_invalid_selection_or_conflicting_constraint_leaves_existing_rows_unchanged():
    sim = _RigidConstraintTestSim(num_envs=2)
    for uid in ("a", "b", "c"):
        _register_object(sim, uid, 2)
    cfg = RigidConstraintCfg("hold", "a", "b")
    weld = sim.create_rigid_constraint(cfg, [0])
    with pytest.raises(ValueError, match="endpoints"):
        sim.create_rigid_constraint(cfg.replace(rigid_object_b_uid="c"), [1])
    with pytest.raises(ValueError):
        weld.set_enabled(torch.tensor([True, False]), [1])
    with pytest.raises(ValueError):
        weld.attach([1, 1])
    assert weld.data.active.tolist() == [True, False]
    assert not sim._arenas[1].created


def test_inference_created_batch_can_be_destroyed_during_normal_teardown():
    sim = _RigidConstraintTestSim(num_envs=2)
    for uid in ("a", "b"):
        _register_object(sim, uid, 2)
    with torch.inference_mode():
        weld = sim.create_rigid_constraint(RigidConstraintCfg("hold", "a", "b"), [0])
    weld.destroy()
    assert not weld.is_bound
    assert "hold" not in sim.rigid_constraints
    assert sim._arenas[0].removed == ["hold_0"]


def test_implicit_frames_keep_simulation_precision_under_float64_default():
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "a", 2)
    _register_object(sim, "b", 2, z=0.3)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        weld = sim.create_rigid_constraint(RigidConstraintCfg("hold", "a", "b"))
        assert weld.data.local_pose_a.dtype == torch.float32
        np.testing.assert_allclose(weld.get_local_pose(1)[0][2, 3], -0.3)
    finally:
        torch.set_default_dtype(previous)


def test_on_demand_enabled_is_a_reset_default_not_an_initial_selection():
    sim = _RigidConstraintTestSim(num_envs=3)
    for uid in ("a", "b"):
        _register_object(sim, uid, 3)
    cfg = RigidConstraintCfg("hold", "a", "b", enabled=True)
    weld = sim.create_rigid_constraint(cfg, [2])
    assert weld.data.active.tolist() == [False, False, True]
    assert weld.cfg.enabled
    weld.detach()
    weld.reset([0, 2])
    assert weld.data.active.tolist() == [True, False, True]


def test_only_fully_released_implicit_welds_can_change_endpoints():
    sim = _RigidConstraintTestSim(num_envs=2)
    for uid in ("tool", "a", "b"):
        _register_object(sim, uid, 2)
    a = RigidConstraintCfg("grasp", "tool", "a")
    b = a.replace(rigid_object_b_uid="b")
    old = sim.create_rigid_constraint(a)
    sim.remove_rigid_constraint("grasp")
    new = sim.create_rigid_constraint(b, [1])
    assert new.rigid_object_b is sim._rigid_objects["b"]
    assert not old.is_bound
    old.destroy()
    assert sim.get_rigid_constraint("grasp") is new
    new.destroy()
    fixed = sim.add_rigid_constraint(a)
    with pytest.raises(ValueError, match="endpoints"):
        sim.create_rigid_constraint(b, [0])
    assert sim.rigid_constraints["grasp"] is fixed


def _register_articulation(sim, uid, link_names, num_envs, z=0.0):
    """Register a mock Articulation with per-link physical bodies and poses."""
    art = MagicMock()
    art.uid = uid
    art.num_instances = num_envs
    art.is_spawn_bound = True
    art.link_names = list(link_names)
    bodies_by_env = [{name: object() for name in link_names} for _ in range(num_envs)]
    entities = []
    for i in range(num_envs):
        ent = MagicMock(name=f"{uid}_{i}")
        ent.render_articulation.get_physical_body.side_effect = (
            lambda link, env_bodies=bodies_by_env[i]: env_bodies.get(link)
        )
        entities.append(ent)
    art._entities = entities
    art._bodies_by_env = bodies_by_env

    def _get_link_pose(link, env_ids=None, to_matrix=True):
        count = num_envs if env_ids is None else len(env_ids)
        pose = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(count, 1, 1)
        pose[:, 2, 3] = z
        return pose

    art.get_link_pose.side_effect = _get_link_pose
    sim._articulations[uid] = art
    return art


def test_rigid_constraint_cfg_newton_solref_and_solimp_validation_and_roundtrip():
    """Validate normalization, round-trip, and rejection of invalid Newton parameters."""
    default_cfg = RigidConstraintCfg("weld", "a", "b")
    assert default_cfg.newton_solref is None
    assert default_cfg.newton_solimp is None

    cfg = RigidConstraintCfg(
        uid="weld",
        body_a=BodyRefCfg("arm", "tip"),
        body_b=BodyRefCfg("tool", "body"),
        newton_solref=[0.004, 1.0],
        newton_solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )
    assert cfg.newton_solref == (0.004, 1.0)
    assert cfg.newton_solimp == (0.95, 0.99, 0.001, 0.5, 2.0)
    restored = RigidConstraintCfg(**cfg.to_dict())
    assert restored == cfg
    assert cfg.replace(newton_solref=(0.01, 1.0)).newton_solref == (0.01, 1.0)

    for bad_solref in (
        (0.0, 1.0),
        (0.004, -1.0),
        (0.004, float("nan")),
        (0.004,),
        (True, 1.0),
        "0.004 1.0",
    ):
        with pytest.raises(ValueError, match="newton_solref"):
            RigidConstraintCfg("weld", "a", "b", newton_solref=bad_solref)

    for bad_solimp in (
        (0.99, 0.9, 0.001, 0.5, 2.0),
        (0.9, 0.95, 0.0, 0.5, 2.0),
        (0.9, 0.95, 0.001, 1.2, 2.0),
        (0.9, 0.95, 0.001, 0.5, 0.5),
        (0.9, 0.95, 0.001),
        "0.9 0.95 0.001 0.5 2.0",
    ):
        with pytest.raises(ValueError, match="newton_solimp"):
            RigidConstraintCfg("weld", "a", "b", newton_solimp=bad_solimp)


def test_articulation_to_articulation_constraint_allowed_and_same_owner_rejected():
    """Two distinct articulation links can be welded; same owner stays rejected."""
    sim = _RigidConstraintTestSim(num_envs=2)
    arm = _register_articulation(sim, "arm", ["base", "tip"], 2, z=1.0)
    tool = _register_articulation(sim, "tool", ["body", "button"], 2, z=0.8)

    with pytest.raises(ValueError, match="distinct owners"):
        sim.add_rigid_constraint(
            RigidConstraintCfg(
                uid="self_weld",
                body_a=BodyRefCfg("arm", "base"),
                body_b=BodyRefCfg("arm", "tip"),
            )
        )
    with pytest.raises(ValueError, match="Unknown constraint link"):
        sim.add_rigid_constraint(
            RigidConstraintCfg(
                uid="bad_link",
                body_a=BodyRefCfg("arm", "tip"),
                body_b=BodyRefCfg("tool", "missing"),
            )
        )

    cfg = RigidConstraintCfg(
        uid="arm_tool",
        body_a=BodyRefCfg("arm", "tip"),
        body_b=BodyRefCfg("tool", "body"),
        newton_solref=(0.004, 1.0),
        newton_solimp=(0.95, 0.99, 0.001, 0.5, 2.0),
    )
    weld = sim.add_rigid_constraint(cfg)
    sim.prepare()
    weld.attach([1])

    assert sim._arenas[0].created == []
    assert len(sim._arenas[1].created) == 1
    name, body_a, body_b, frame_a, frame_b = sim._arenas[1].created[0]
    assert name == "arm_tool_1"
    assert body_a is arm._bodies_by_env[1]["tip"]
    assert body_b is tool._bodies_by_env[1]["body"]
    np.testing.assert_allclose(frame_a, np.eye(4), atol=1e-6)
    np.testing.assert_allclose(frame_b[:3, 3], [0.0, 0.0, 0.2], atol=1e-5)

    weld.detach([1])
    assert sim._arenas[1].removed == ["arm_tool_1"]
    weld.destroy()
    assert "arm_tool" not in sim.rigid_constraints


def test_conflicting_newton_solver_params_rejected_unless_dormant_on_demand():
    """Verify declare/create checks on newton_solref and newton_solimp."""
    sim = _RigidConstraintTestSim(num_envs=2)
    _register_object(sim, "a", 2)
    _register_object(sim, "b", 2)

    declared_cfg = RigidConstraintCfg("hold", "a", "b", newton_solref=(0.004, 1.0))
    declared = sim.declare_rigid_constraint(declared_cfg)
    # Matching re-declaration is idempotent.
    assert sim.declare_rigid_constraint(declared_cfg) is declared
    # Conflicting solver params on declaration raise.
    with pytest.raises(ValueError, match="Newton solver parameters"):
        sim.declare_rigid_constraint(declared_cfg.replace(newton_solref=(0.02, 1.0)))
    # Activating via create with omitted solver params reuses declared batch.
    sim.prepare()
    assert (
        sim.create_rigid_constraint(RigidConstraintCfg("hold", "a", "b"), [0])
        is declared
    )
    # Explicit conflicting solver params during create raise.
    with pytest.raises(ValueError, match="Newton solver parameters"):
        sim.create_rigid_constraint(
            declared_cfg.replace(newton_solref=(0.01, 1.0)), [1]
        )
    declared.destroy()

    # On-demand weld can change solver params once all arenas are released.
    first = sim.create_rigid_constraint(declared_cfg, [0])
    sim.remove_rigid_constraint("hold")
    updated = sim.create_rigid_constraint(
        declared_cfg.replace(newton_solref=(0.01, 1.0)), [1]
    )
    assert updated is not first
    assert updated.cfg.newton_solref == (0.01, 1.0)
    assert not first.is_bound
