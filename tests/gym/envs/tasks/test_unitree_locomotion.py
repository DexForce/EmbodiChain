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

import ast
from pathlib import Path

import pytest
import torch

from embodichain.extensions.tasks.locomotion.velocity.contracts.g1 import (
    config as g1_config,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.g1 import mdp as g1_mdp
from embodichain.extensions.tasks.locomotion.velocity.contracts.go1 import (
    config as go1_config,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.go1 import (
    mdp as go1_mdp,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.go2 import (
    config as go2_config,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.go2 import (
    mdp as go2_mdp,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.h1_2 import (
    config as h1_config,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.h1_2 import (
    mdp as h1_mdp,
)

from embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c import (
    config as anymal_config,
    mdp as anymal_mdp,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.microduck import (
    config as microduck_config,
    mdp as microduck_mdp,
)


@pytest.mark.parametrize(
    ("load", "action_target", "action_dim", "actor_dim", "critic_dim"),
    [
        (g1_config.load_config, g1_mdp.action_target, 29, 98, 113),
        (anymal_config.load_config, anymal_mdp.action_target, 12, 48, 48),
        (microduck_config.load_config, microduck_mdp.action_target, 14, 53, 68),
        (go1_config.load_config, go1_mdp.action_target, 12, 48, 72),
        (go2_config.load_config, go2_mdp.action_target, 12, 47, 74),
        (h1_config.load_config, h1_mdp.action_target, 27, 92, 107),
    ],
)
def test_contract_dimensions_and_action_mapping(
    load, action_target, action_dim: int, actor_dim: int, critic_dim: int
):
    config = load()
    action = torch.zeros((2, action_dim))

    target = action_target(config, action)

    assert target.shape == (2, action_dim)
    assert config.actor_observation_dim == actor_dim
    assert config.critic_observation_dim == critic_dim
    assert torch.allclose(
        target[0], torch.tensor(config.default_joint_position, dtype=torch.float32)
    )


def test_contract_package_has_no_backend_imports():
    root = Path(
        "extensions/src/embodichain/extensions/tasks/locomotion/velocity/contracts"
    )
    forbidden = ("embodichain.lab", "dexsim")
    imports: set[str] = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
    assert not any(name.startswith(forbidden) for name in imports)


def test_heading_commands_consume_xyzw_quaternions() -> None:
    import math
    from types import SimpleNamespace
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    env = SimpleNamespace(
        velocity_task_config=SimpleNamespace(
            data={"commands": {"twist": {"heading_control_stiffness": 1.0}}}
        ),
        robot=SimpleNamespace(
            body_data=SimpleNamespace(
                root_pose=torch.tensor(
                    [[0.0, 0.0, 1.0, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]]
                )
            )
        ),
        _heading_target=torch.tensor([math.pi / 2]),
        _active_command_ranges=lambda: ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        _heading_env=torch.tensor([True]),
        _standing_env=torch.tensor([False]),
        command=torch.zeros((1, 3)),
    )
    EmbodiChainVelocityEnv._update_heading_commands(env)
    torch.testing.assert_close(env.command, torch.zeros((1, 3)), atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    "yaw_limits", [(-1.0, 0.7), (-4.0, 4.0), (1.0, -1.0), (float("nan"), 1.0)]
)
def test_cuda_heading_commands_match_torch_on_current_stream(yaw_limits) -> None:
    import math
    from types import SimpleNamespace

    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        angles = torch.tensor(
            [0.0, 0.0, 0.5, -0.75, 3.0, -3.0, 1.5, -1.5, 1.0, 0.0], device="cuda"
        )
        size = len(angles)
        pose = torch.zeros(size, 14, device="cuda")[:, ::2]
        pose[:, 5] = torch.sin(angles * 0.5)
        pose[:, 6] = torch.cos(angles * 0.5)
        # Near a vertical pitch the yaw projection has a small denominator.
        pose[2, 3:7] = torch.tensor(
            [-0.42497495, 0.58173221, 0.42049861, 0.55151141], device="cuda"
        )
        targets = torch.tensor(
            [
                math.pi,
                -math.pi,
                -3.07471013,
                -1.0,
                -3.0,
                3.0,
                0.0,
                float("nan"),
                1.5,
                0.0,
            ],
            device="cuda",
        )
        heading = torch.tensor(
            [1, 1, 1, 1, 1, 1, 0, 1, 0, 1], dtype=torch.bool, device="cuda"
        )
        standing = torch.tensor(
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.bool, device="cuda"
        )
        bounds = torch.tensor([[-1, 1], [-1, 1], yaw_limits], device="cuda")
        storage = torch.arange(size * 6, dtype=torch.float32, device="cuda").reshape(
            size, 6
        )
        before = storage.clone()
        env = SimpleNamespace(
            command=storage[:, ::2],
            robot=SimpleNamespace(body_data=SimpleNamespace(root_pose=pose)),
            velocity_task_config=SimpleNamespace(
                data={"commands": {"twist": {"heading_control_stiffness": 1.0}}}
            ),
            _heading_target=targets,
            _heading_env=heading,
            _standing_env=standing,
            _active_command_ranges=lambda: bounds,
        )
        update = EmbodiChainVelocityEnv._update_heading_commands
        update(env)
        expected = storage.clone()
        storage.copy_(before)
        with torch.no_grad():
            update(env)
        torch.testing.assert_close(
            storage, expected, atol=5e-7, rtol=1e-6, equal_nan=True
        )
        storage.copy_(before)
        with torch.inference_mode():
            update(env)
        torch.testing.assert_close(
            storage, expected, atol=5e-7, rtol=1e-6, equal_nan=True
        )


@pytest.mark.no_sim
def test_reset_write_follows_current_policy_joint_order() -> None:
    from types import SimpleNamespace

    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    env = object.__new__(EmbodiChainVelocityEnv)
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    positions = torch.zeros(1, 3)

    def set_state(*, joint_ids, qpos, **kwargs):
        positions[:, joint_ids] = qpos

    env.robot = SimpleNamespace(joint_names=["a", "b", "c"], set_state=set_state)
    env.velocity_task_config = SimpleNamespace(joint_names=["b", "a"])
    rows = torch.tensor([0])
    pose = torch.zeros(1, 7)
    values = torch.tensor([[10.0, 20.0]])

    with torch.inference_mode():
        env._initialize_policy_joint_ids()
        assert env._policy_joint_ids_for_write() == (1, 0)
        env.policy_joint_ids.copy_(torch.tensor([2, 1]))
        env._write_episode_initial_state(rows, pose, values)
        torch.testing.assert_close(positions, torch.tensor([[0.0, 20.0, 10.0]]))

        positions.zero_()
        env.policy_joint_ids = torch.tensor([0, 2])
        env._write_episode_initial_state(rows, pose, values)
        torch.testing.assert_close(positions, torch.tensor([[10.0, 0.0, 20.0]]))


def test_locomotion_state_binds_new_action_term_buffers() -> None:
    """Velocity state reads current, previous, and encoder-bias buffers."""
    from types import SimpleNamespace

    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    term = SimpleNamespace(
        raw_actions=torch.ones(2, 3),
        previous_raw_actions=torch.full((2, 3), 2.0),
        position_bias=torch.full((2, 3), 0.1),
    )
    env = SimpleNamespace(
        action_manager=SimpleNamespace(get_term_by_contract=lambda contract: term),
    )

    EmbodiChainVelocityEnv._bind_locomotion_action_state(env)

    assert env.locomotion_action is term.raw_actions
    assert env.last_locomotion_action is term.previous_raw_actions
    assert env.encoder_bias is term.position_bias


def test_locomotion_state_keeps_legacy_named_action_binding() -> None:
    """A compatible named custom action remains valid without a contract ID."""
    from types import SimpleNamespace

    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    term = SimpleNamespace(
        raw_actions=torch.ones(2, 3),
        previous_raw_actions=torch.full((2, 3), 2.0),
        position_bias=torch.full((2, 3), 0.1),
    )

    def unexpected_contract_lookup(contract: str) -> None:
        raise AssertionError(f"unexpected contract lookup: {contract}")

    env = SimpleNamespace(
        action_manager=SimpleNamespace(
            get_term=lambda name: term,
            get_term_by_contract=unexpected_contract_lookup,
        ),
    )

    EmbodiChainVelocityEnv._bind_locomotion_action_state(env)

    assert env.locomotion_action is term.raw_actions
    assert env.last_locomotion_action is term.previous_raw_actions
    assert env.encoder_bias is term.position_bias


@pytest.mark.parametrize("robot", ["g1", "h1_2", "go1", "go2"])
@pytest.mark.parametrize("backend", ["default", "newton"])
def test_unitree_deployments_preserve_task_physics(
    robot: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.sim import cfg as sim_cfg
    from embodichain.utils.utility import load_config

    monkeypatch.setattr(sim_cfg, "get_data_path", lambda value: value)
    name = "env.yaml" if backend == "default" else "env.newton.yaml"
    path = Path(
        f"extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/velocity/{robot}_flat/{name}"
    )
    config = config_to_cfg(
        load_config(str(path)),
        source_path=path,
        manager_modules=[
            f"embodichain.extensions.tasks.locomotion.managers.{module}"
            for module in ("observations", "rewards")
        ],
    )
    assert config.sim_cfg.physics_dt == pytest.approx(0.005)
    if backend == "default":
        assert config.sim_cfg.physics_cfg.to_dexsim_args()["cache_material"] is True
    else:
        assert config.sim_cfg.physics_cfg.sync_to_renderer is False
    assert config.sim_steps_per_control == 4
    assert config.max_episode_steps == 1000
    assert config.robot.root_props.fixed_base is False
    assert config.robot.root_props.self_collision_enabled is (robot in {"g1", "h1_2"})
    assert config.robot.asset_physics_mode == "overlay"
    assert config.sensor[0].articulation_cfg_list[0].link_name_list == []


@pytest.mark.parametrize("backend", ["default", "newton"])
@pytest.mark.parametrize(
    ("robot", "env_name"),
    [
        ("go1", "UnitreeGo1FlatEnv"),
        ("go2", "UnitreeGo2FlatEnv"),
        ("g1", "UnitreeG1FlatEnv"),
        ("h1_2", "UnitreeH12FlatEnv"),
        ("anymal_c", "ANYmalCFlatEnv"),
        ("microduck", "MicroDuckFlatEnv"),
    ],
)
def test_locomotion_env_preserves_ordered_unbounded_joint_actions(
    robot: str, env_name: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Official task configs preserve policy order and actions outside ±1."""
    from importlib import import_module
    from types import SimpleNamespace

    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.gym.envs.managers.action_manager import ActionManager
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.sim import cfg as sim_cfg
    from embodichain.utils.utility import load_config

    env_type = getattr(
        import_module(f"embodichain.extensions.tasks.locomotion.velocity.{robot}_flat"),
        env_name,
    )
    task = env_type.velocity_task_config

    monkeypatch.setattr(sim_cfg, "get_data_path", lambda value: value)
    filename = "env.yaml" if backend == "default" else "env.newton.yaml"
    path = (
        Path(
            f"extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/velocity/{robot}_flat"
        )
        / filename
    )
    cfg = config_to_cfg(
        load_config(path),
        source_path=path,
        manager_modules=[
            f"embodichain.extensions.tasks.locomotion.managers.{module}"
            for module in ("observations", "rewards")
        ],
    )
    captured: dict[str, object] = {}

    def capture_init(self, resolved_cfg, **kwargs) -> None:
        del self, kwargs
        captured["cfg"] = resolved_cfg

    monkeypatch.setattr(EmbodiedEnv, "__init__", capture_init)

    env_type(cfg)

    resolved = captured["cfg"]
    params = resolved.actions.joint_position.params
    assert "part_name" not in params
    assert params["joint_names"] == task.joint_names
    assert params["preserve_order"] is True

    action_env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        robot=SimpleNamespace(
            joint_names=list(task.joint_names),
            cfg=SimpleNamespace(init_qpos=task.default_joint_position),
        ),
    )
    manager = ActionManager(
        {"joint_position": resolved.actions.joint_position}, action_env
    )
    # Values outside ±1 must reach the calibrated offset-and-scale mapping.
    actions = torch.full((2, task.action_dim), 2.0)
    actions[1].neg_()
    manager.process_action(actions)

    term = manager.get_term("joint_position")
    assert torch.isneginf(torch.as_tensor(term.action_space.low)).all()
    assert torch.isposinf(torch.as_tensor(term.action_space.high)).all()
    torch.testing.assert_close(term.raw_actions, actions)
    torch.testing.assert_close(
        term.processed_actions,
        torch.tensor(task.default_joint_position)
        + actions * torch.tensor(task.action_scale),
    )


@pytest.mark.parametrize("backend", ["default", "newton"])
def test_locomotion_keeps_explicit_robot_overrides(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task initialization must preserve caller overrides of catalog defaults."""
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.sim import cfg as sim_cfg
    from embodichain.utils.utility import load_config
    from embodichain.extensions.tasks.locomotion.velocity.go2_flat import (
        UnitreeGo2FlatEnv,
    )

    monkeypatch.setattr(sim_cfg, "get_data_path", lambda value: value)
    filename = "env.yaml" if backend == "default" else "env.newton.yaml"
    path = (
        Path(
            "extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/velocity/go2_flat"
        )
        / filename
    )
    raw = load_config(path)
    override = 12.5  # Deliberately different from the model's hip stiffness of 20.
    raw["robot"]["joint_drive_props"] = {"stiffness": {"FL_hip_joint": override}}
    raw["robot"]["root_props"] = {"self_collision_enabled": True}
    cfg = config_to_cfg(
        raw,
        source_path=path,
        manager_modules=[
            f"embodichain.extensions.tasks.locomotion.managers.{module}"
            for module in ("observations", "rewards")
        ],
    )
    monkeypatch.setattr(EmbodiedEnv, "__init__", lambda self, cfg, **kwargs: None)

    UnitreeGo2FlatEnv(cfg)

    assert cfg.robot.joint_drive_props.stiffness["FL_hip_joint"] == override
    assert cfg.robot.joint_drive_props.stiffness["FR_hip_joint"] == 20.0
    assert cfg.robot.root_props.fixed_base is False
    assert cfg.robot.root_props.self_collision_enabled is True
    assert cfg.robot.root_props.min_position_iters == 4
    assert cfg.robot.root_props.min_velocity_iters == 0


def test_policy_viewer_target_pose_preserves_world_xyzw_and_copies_state():
    from types import SimpleNamespace

    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    pose = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.6, 0.8]])
    env = SimpleNamespace(
        robot=SimpleNamespace(body_data=SimpleNamespace(root_pose=pose))
    )
    target = EmbodiChainVelocityEnv.get_policy_viewer_target_pose(env)
    assert target.tolist() == pytest.approx(pose[0].tolist())
    target[:] = 0
    assert pose[0].tolist() == pytest.approx([1, 2, 3, 0, 0, 0.6, 0.8])


@pytest.mark.parametrize(
    "rough,override,expected",
    [
        (False, {}, 0.5),
        (True, {}, 1.0),
        (False, {"clip": None}, 1.0),
        (True, {"clip": 0.5}, 0.25),
    ],
)
def test_environment_action_clipping_defaults_and_overrides(
    monkeypatch, rough, override, expected
):
    from dataclasses import dataclass
    from types import SimpleNamespace, MethodType
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.gym.envs.managers.actions import DefaultJointPositionAction
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )
    from embodichain.extensions.tasks.locomotion.velocity.rough.runtime import (
        RoughVelocityEnv,
    )

    @dataclass
    class State:
        qpos: torch.Tensor

    cls = RoughVelocityEnv if rough else EmbodiChainVelocityEnv
    host = object.__new__(cls)
    host.state_type = State
    host.velocity_task_config = SimpleNamespace(
        data={}, joint_names=["joint"], default_joint_position=[0.0], action_scale=[0.5]
    )
    params = dict(override)
    cfg = SimpleNamespace(
        robot=object(), actions={"joint_position": SimpleNamespace(params=params)}
    )
    monkeypatch.setattr(EmbodiedEnv, "__init__", lambda *args, **kwargs: None)
    cls.__init__(host, cfg)
    term = SimpleNamespace(
        num_envs=1,
        action_dim=1,
        _raw_actions=torch.zeros(1, 1),
        _previous_raw_actions=torch.zeros(1, 1),
        _processed_actions=torch.zeros(1, 1),
        _offset=torch.tensor(params["offset"]),
        _scale=torch.tensor(params["scale"]),
        position_bias=torch.zeros(1, 1),
        _clip=params["clip"],
    )
    term._store_raw = MethodType(DefaultJointPositionAction._store_raw, term)
    DefaultJointPositionAction.process_actions(term, torch.tensor([[2.0]]))
    assert term._processed_actions.item() == expected


@pytest.fixture
def velocity_state_host():
    from dataclasses import fields
    from types import SimpleNamespace

    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    quarter_turn = 2**-0.5
    joints = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    body = SimpleNamespace(
        fetch_state=lambda: {
            "qpos": joints,
            "qvel": joints + 100,
            "root_pose": torch.tensor(
                [
                    [1, 2, 3, 0, 0, quarter_turn, quarter_turn],
                    [4, 5, 6, 0, 0, 0, 1],
                ]
            ),
            "root_lin_vel": torch.tensor([[1.0, 2, 3], [4.0, 5, 6]]),
            "root_ang_vel": torch.tensor([[4.0, 5, 6], [7.0, 8, 9]]),
        },
        qpos_limits=torch.tensor([-2.0, 2.0]).repeat(2, 12, 1),
        body_link_pose=torch.tensor(
            [
                [1, 2, 3, 0, 0, 0, 1],
                [4, 5, 6, 0, 0, quarter_turn, quarter_turn],
                [7, 8, 9, 0, 0, quarter_turn, quarter_turn],
            ]
        ).repeat(2, 1, 1),
        body_link_vel=torch.tensor(
            [[1.0, 2, 3, 0, 0, 2], [2.0, 5, 6, 0, 0, 3], [7.0, 8, 9, 0, 0, 4]]
        ).repeat(2, 1, 1),
    )
    host = object.__new__(EmbodiChainVelocityEnv)
    host._num_envs = 2
    host.sim = SimpleNamespace(device=torch.device("cpu"))
    host.robot = SimpleNamespace(
        body_data=body,
        get_qf=lambda: joints + 200,
        default_link_masses=torch.tensor([[1.0, 2, 3]]).repeat(2, 1),
    )
    host.state_type = anymal_mdp.ANYmalCState
    host._state_fields = frozenset(field.name for field in fields(host.state_type))
    host._state_cache = None
    host.velocity_task_config = anymal_config.load_config()
    host.policy_joint_ids = torch.arange(11, -1, -1)
    host.foot_link_ids = [2, 0]
    host.orientation_link_id = 1
    host._foot_offsets = torch.tensor([[1.0, 0, 0], [0.0, 0, 1]])
    host._imu_offset = None
    host._foot_contacts = SimpleNamespace(
        found=torch.tensor([[True, False], [False, True]]),
        peak_force=torch.zeros(2, 2, 3),
        first_contact=torch.tensor([[False, True], [True, False]]),
        current_air_time=torch.tensor([[0.0, 0.2], [0.3, 0.0]]),
        last_air_time=torch.tensor([[0.4, 0.5], [0.6, 0.7]]),
    )
    host._illegal_contacts = SimpleNamespace(
        peak_force=torch.tensor([[[3.0, 4, 0]], [[0.0, 0, 6]]])
    )
    host._filtered_base_lin_vel_b = torch.zeros(2, 3)
    host._filtered_base_ang_vel_b = torch.zeros(2, 3)
    host.command = torch.tensor([[1.0, 2, 3], [4.0, 5, 6]])
    host.reward_command = host.command.clone()
    host._gait_frequency = torch.ones(2)
    host._gait_process = torch.zeros(2)
    host._joint_acceleration = torch.ones(2, 12)
    host.locomotion_action = torch.full((2, 12), 0.1)
    host.last_locomotion_action = torch.full((2, 12), 0.2)
    host._episode_step = torch.tensor([2, 3])
    host._root_acceleration_w = torch.zeros(2, 6)
    host.encoder_bias = torch.zeros(2, 12)
    host._foot_swing_height_cost = torch.zeros(2, 2)
    return host


def test_anymal_state_reads_only_consumed_articulation_fields(velocity_state_host):
    """ANYmal retains its complete state without requiring link-state reads."""
    host = velocity_state_host
    del host.robot.body_data.body_link_pose
    del host.robot.body_data.body_link_vel

    state = host.get_velocity_locomotion_state()

    expected = anymal_mdp.ANYmalCState(
        base_lin_vel_b=torch.tensor([[2.0, -1, 3], [4.0, 5, 6]]),
        base_ang_vel_b=torch.tensor([[5.0, -4, 6], [7.0, 8, 9]]),
        projected_gravity_b=torch.tensor([[0.0, 0, -1], [0.0, 0, -1]]),
        command=torch.tensor([[1.0, 2, 3], [4.0, 5, 6]]),
        joint_pos=torch.tensor(
            [list(range(11, -1, -1)), list(range(23, 11, -1))], dtype=torch.float32
        ),
        joint_vel=torch.tensor(
            [list(range(111, 99, -1)), list(range(123, 111, -1))], dtype=torch.float32
        ),
        joint_acc=torch.ones(2, 12),
        joint_torque=torch.tensor(
            [list(range(211, 199, -1)), list(range(223, 211, -1))], dtype=torch.float32
        ),
        action=torch.full((2, 12), 0.1),
        last_action=torch.full((2, 12), 0.2),
        episode_step=torch.tensor([2, 3]),
        root_height=torch.tensor([3.0, 6]),
        foot_air_time=torch.tensor([[0.0, 0.2], [0.3, 0.0]]),
        last_foot_air_time=torch.tensor([[0.4, 0.5], [0.6, 0.7]]),
        first_foot_contact=torch.tensor([[0.0, 1], [1.0, 0]]),
        illegal_contact_force_by_body=torch.tensor([[5.0], [6.0]]),
    )
    for name, value in vars(expected).items():
        torch.testing.assert_close(getattr(state, name), value)


@pytest.mark.parametrize(
    "field_name",
    [
        "foot_pos_w",
        "foot_quat_w",
        "foot_height",
        "foot_vel_w",
        "reward_body_ang_vel_w",
        "orientation_projected_gravity_b",
        "angular_momentum_w",
    ],
)
def test_locomotion_state_keeps_link_frame_quantities(velocity_state_host, field_name):
    """Declared link fields keep policy order, site offsets and world frames."""
    from dataclasses import make_dataclass

    expected = {
        "foot_pos_w": torch.tensor([[7.0, 9, 9], [1.0, 2, 4]]).repeat(2, 1, 1),
        "foot_quat_w": torch.tensor(
            [[0.0, 0, 2**-0.5, 2**-0.5], [0.0, 0, 0, 1]]
        ).repeat(2, 1, 1),
        "foot_height": torch.tensor([[9.0, 4]]).repeat(2, 1),
        "foot_vel_w": torch.tensor([[3.0, 8, 9], [1.0, 2, 3]]).repeat(2, 1, 1),
        "reward_body_ang_vel_w": torch.tensor([[0.0, 0, 3]]).repeat(2, 1),
        "orientation_projected_gravity_b": torch.tensor([[0.0, 0, -1]]).repeat(2, 1),
        "angular_momentum_w": torch.tensor([[0.0, 4, -4]]).repeat(2, 1),
    }
    host = velocity_state_host
    host.state_type = make_dataclass("LinkState", [(field_name, torch.Tensor)])
    host._state_fields = frozenset({field_name})

    state = host.get_velocity_locomotion_state()

    torch.testing.assert_close(getattr(state, field_name), expected[field_name])


def test_locomotion_state_imu_offset_requires_link_velocity(velocity_state_host):
    """An IMU site changes base velocity even without explicit link-state fields."""
    host = velocity_state_host
    host._imu_offset = torch.tensor([1.0, 0, 0]).expand(2, -1)

    state = host.get_velocity_locomotion_state()

    # The +X site rotates to +Y; omega cross offset adds [-3, 0, 0].
    torch.testing.assert_close(
        state.base_lin_vel_b, torch.tensor([[5.0, 1, 6]]).repeat(2, 1)
    )
    torch.testing.assert_close(
        state.base_ang_vel_b, torch.tensor([[0.0, 0, 3]]).repeat(2, 1)
    )
