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

"""Verify packaged rough-terrain velocity definitions, curriculum and runtime."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from dexsim.spawn import (
    CollisionDesc,
    GeometryDesc,
    NewtonCollisionDesc,
    ObjectDesc,
    RenderDesc,
)

from embodichain.lab.gym.envs.episode_context import EpisodeContext
from embodichain.lab.gym.envs.managers.action_manager import ActionTermCfg
from embodichain.lab.gym.envs.managers.actions import DefaultJointPositionAction
from embodichain.lab.sim.sim_manager import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.spawn.descriptors import _joint_property_matches
from embodichain.extensions.tasks.locomotion.velocity.rough.curriculum import (
    TerrainCurriculum,
)
from embodichain.extensions.tasks.locomotion.velocity.rough.config import load_config
from embodichain.extensions.tasks.locomotion.velocity.rough.environment import (
    load_rough_env_cfg,
)
from embodichain.extensions.tasks.locomotion.velocity.rough.runtime import (
    RoughVelocityEnv,
)
from embodichain.extensions.tasks.locomotion.velocity.rough.terrain import HeightScanner
from embodichain.extensions.tasks.locomotion.velocity.rough.mdp import (
    RoughVelocityConstants,
    RoughVelocityState,
    action_target,
    build_observation,
    compute_rewards,
    compute_termination,
    dc_motor_effort,
    update_contact_times,
)

__all__ = []


@pytest.mark.no_sim
@pytest.mark.parametrize("deferred", [False, True])
def test_terminal_observation_owns_finished_rows(deferred: bool) -> None:
    env = object.__new__(RoughVelocityEnv)
    env._reference_defer_observations = deferred
    values = torch.arange(12).reshape(3, 4)
    fields = {"policy": values, "critic": values + 4}

    def read_obs(**kwargs):
        assert not env._reference_defer_observations
        return fields

    env.get_obs = Mock(side_effect=read_obs)
    result = env._terminal_observation({} if deferred else fields, torch.tensor([2, 0]))
    assert env.get_obs.call_count == int(deferred)
    assert env._reference_defer_observations == deferred
    for field, value in fields.items():
        expected = value[[2, 0]].clone()
        value.zero_()
        torch.testing.assert_close(result[field], expected)


def _rough_observation_env(num_envs: int) -> RoughVelocityEnv:
    env = object.__new__(RoughVelocityEnv)
    env._num_envs = num_envs
    env.cfg = SimpleNamespace(seed=42, randomization=True, sim_steps_per_control=4)
    env.sim_cfg = SimpleNamespace(physics_dt=0.005)
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    cfg = env.velocity_task_config = load_config("g1_rough")
    env.command = torch.zeros(num_envs, 3)
    env._reference_constants = None
    env._locomotion_generator = torch.Generator().manual_seed(42)
    state = RoughVelocityState(
        **{field.name: torch.zeros(num_envs, 3) for field in fields(RoughVelocityState)}
    )
    state.joint_pos = state.joint_vel = state.action = torch.zeros(
        num_envs, cfg.action_dim
    )
    state.height_scan = torch.zeros(num_envs, 187)
    env.get_velocity_locomotion_state = lambda: state
    return env


@pytest.mark.no_sim
@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("corruption", [False, True])
def test_terminal_observation_uses_configured_noise(deferred, corruption):
    env = _rough_observation_env(4)

    def observe():
        env._observation_cache = None
        policy, critic = env.build_velocity_locomotion_observations(
            enable_corruption=corruption
        )
        return {"policy": policy, "critic": critic}

    env.get_obs = observe
    noise_generator = env.get_generator("locomotion.observation_noise")
    initial_rng = noise_generator.get_state()
    rows = torch.tensor([2, 0])
    expected = observe()["policy"][rows]
    expected_rng = noise_generator.get_state()
    assert torch.equal(initial_rng, expected_rng) != corruption
    noise_generator.set_state(initial_rng)
    env._reference_events_deferred = True
    env._reference_defer_observations = deferred
    result = env._terminal_observation({} if deferred else observe(), rows)
    assert torch.equal(noise_generator.get_state(), expected_rng)
    for value in result.values():
        torch.testing.assert_close(value, expected, atol=0, rtol=0)


@pytest.mark.no_sim
def test_observation_mode_preserves_due_commands_and_pushes(monkeypatch):
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    def observe(env, **kwargs):
        env._observation_cache = None
        policy, _ = env.build_velocity_locomotion_observations(enable_corruption=True)
        return {"policy": policy}

    def parent_step(env, action, **kwargs):
        return env.get_obs(), None, None, None, {}

    monkeypatch.setattr(EmbodiChainVelocityEnv, "step", parent_step)
    monkeypatch.setattr(EmbodiChainVelocityEnv, "get_obs", observe)
    monkeypatch.setattr(RoughVelocityEnv, "_extend_obs", lambda env, obs: observe(env))

    def run(policy_only):
        env = _rough_observation_env(2)
        env._reference_task_managers_only = True
        env._state_cache = None
        env._global_control_step = 0
        env._command_steps_remaining = torch.ones(2, dtype=torch.long)
        env._command_steps_until_check = 1
        env._heading_target = torch.zeros(2)
        env._gait_frequency = torch.zeros(2)
        env._standing_env = torch.zeros(2, dtype=torch.bool)
        env._heading_env = torch.zeros_like(env._standing_env)
        env._forward_env = torch.zeros_like(env._standing_env)
        env._push_remaining = torch.zeros(2)
        pose = torch.zeros(2, 7)
        pose[:, 6] = 1
        env.robot = SimpleNamespace(
            body_data=SimpleNamespace(root_pose=pose, root_vel=torch.zeros(2, 6)),
            set_state=Mock(),
        )
        env.step(torch.zeros(2, 37), policy_observations_only=policy_only)
        env.robot.set_state.assert_called_once()
        assert (env._command_steps_remaining > 1).all()
        return (
            env.command,
            env.robot.set_state.call_args.kwargs["root_velocity"],
            env._command_steps_remaining,
            env._push_remaining,
        )

    for full, policy_only in zip(run(False), run(True), strict=True):
        torch.testing.assert_close(full, policy_only, rtol=0, atol=0)


@pytest.mark.no_sim
def test_terminal_observation_restores_deferral_on_error() -> None:
    env = object.__new__(RoughVelocityEnv)
    env._reference_defer_observations = True
    env.get_obs = Mock(side_effect=RuntimeError("sensor read failed"))
    with pytest.raises(RuntimeError, match="sensor read failed"):
        env._terminal_observation({}, torch.tensor([1]))
    assert env._reference_defer_observations


@pytest.mark.no_sim
@pytest.mark.parametrize("explicit", [False, True])
def test_velocity_drive_mode_matches_effort_owner(monkeypatch, explicit: bool) -> None:
    """Only explicit effort control removes the native position and velocity drives."""
    from embodichain.lab.gym.envs import EmbodiedEnv

    env = object.__new__(RoughVelocityEnv)
    env.velocity_task_config = load_config("g1_rough")
    env.explicit_pd_effort_control = explicit
    drive = SimpleNamespace(
        target_mode="position_velocity", stiffness=25.0, damping=0.5
    )
    cfg = SimpleNamespace(robot=SimpleNamespace(joint_drive_props=drive), actions={})
    monkeypatch.setattr(EmbodiedEnv, "__init__", lambda self, cfg: None)

    RoughVelocityEnv.__init__(env, cfg)

    assert drive.target_mode == ("none" if explicit else "position_velocity")
    assert drive.stiffness == (0.0 if explicit else 25.0)
    assert drive.damping == (0.0 if explicit else 0.5)


@pytest.mark.no_sim
@pytest.mark.parametrize("explicit_pd", [False, True])
def test_runtime_uses_configured_action_targets(explicit_pd: bool) -> None:
    """Configured scale, offset and encoder bias reach both drive modes."""
    config = load_config("g1_rough")
    env = object.__new__(RoughVelocityEnv)
    env._num_envs = 2
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env.robot = SimpleNamespace(
        joint_names=list(config.joint_names),
        cfg=SimpleNamespace(init_qpos=config.default_joint_position),
        body_data=SimpleNamespace(
            articulation_view=SimpleNamespace(apply_state=Mock())
        ),
    )
    term = DefaultJointPositionAction(
        ActionTermCfg(
            params={
                "joint_names": config.joint_names,
                "preserve_order": True,
                "offset": -0.3,
                "scale": 0.1,
                "clip": None,
            }
        ),
        env,
    )
    env.action_manager = SimpleNamespace(
        get_term=lambda name: term, action_trace=lambda: None
    )
    env._bind_locomotion_action_state()
    env.encoder_bias[:] = torch.tensor([[0.02], [0.04]])
    action = torch.tensor([[1.0], [2.0]]).expand(2, config.action_dim)
    term.process_actions(action)
    env.velocity_task_config = config
    env._reference_constants = RoughVelocityConstants.from_config(config, action)
    env.explicit_pd_effort_control = explicit_pd
    env.policy_joint_ids = torch.arange(config.action_dim)
    env._position_target = torch.empty_like(action)

    env._step_action(action)

    # offset + scale * action - bias: -0.3 + 0.1 * [1, 2] - [0.02, 0.04].
    expected = torch.tensor([[-0.22], [-0.14]]).expand_as(action)
    torch.testing.assert_close(env._position_target, expected)
    if not explicit_pd:
        applied = env.robot.body_data.articulation_view.apply_state.call_args
        torch.testing.assert_close(applied.kwargs["target_qpos"], expected)


@pytest.mark.no_sim
def test_reference_observation_preserves_reset_contact_rows() -> None:
    """Observation reads preserve cleared contact rows and update other sensors."""
    calls = []
    contacts = SimpleNamespace(
        update=lambda **kwargs: pytest.fail("reset contacts must not be queried"),
        get_data=lambda: {"is_valid": torch.zeros((2, 1), dtype=torch.bool)},
    )
    camera = SimpleNamespace(
        requires_substep_update=False,
        update=lambda **kwargs: calls.append(kwargs),
        get_data=lambda: torch.ones((2, 1)),
    )
    scheduled = Mock(
        requires_substep_update=False, cfg=SimpleNamespace(sample_phase="physics")
    )
    scheduled.get_data.return_value = torch.zeros((2, 1))
    env = SimpleNamespace(
        sim=SimpleNamespace(render_camera_group=lambda ids: calls.append(ids)),
        _camera_group_ids=[3],
        num_envs=2,
        device=torch.device("cpu"),
        sensors={
            "locomotion_contacts": contacts,
            "camera": camera,
            "scheduled": scheduled,
        },
        _reference_sensor=contacts,
    )
    obs = RoughVelocityEnv._get_sensor_obs(env)
    assert not obs["locomotion_contacts"]["is_valid"].any()
    assert obs["camera"].eq(1).all()
    assert obs["scheduled"].eq(0).all()
    scheduled.update.assert_not_called()
    assert calls == [[3], {"fetch_only": True}]


@pytest.mark.no_sim
def test_reference_uses_control_frame_contacts_without_parent_histories() -> None:
    """Reference normal-force histories replace the generic substep histories."""
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    registered = []
    sensor = SimpleNamespace(
        get_actor_ids=lambda *args: torch.tensor([[1]]),
        create_history=lambda name, *args, **kwargs: registered.append(name),
    )
    env = object.__new__(EmbodiChainVelocityEnv)
    env.get_sensor = lambda name: sensor
    env.robot = SimpleNamespace(uid="robot")
    env._state_fields = frozenset()
    env._initialize_contact_histories()
    assert registered == ["feet", "illegal"]
    registered.clear()
    reference = object.__new__(RoughVelocityEnv)
    reference.get_sensor = lambda name: sensor
    reference._initialize_contact_histories()
    assert registered == []


@pytest.mark.no_sim
@pytest.mark.parametrize("native_go2", [False, True])
def test_joint_acceleration_matches_reference_update_interval(
    monkeypatch, native_go2
) -> None:
    """Match G1's final 5 ms derivative and Go2's fused 20 ms derivative."""
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    env = object.__new__(RoughVelocityEnv)
    env.sim_cfg = SimpleNamespace(physics_dt=0.005)
    env.cfg = SimpleNamespace(sim_steps_per_control=4)
    env.policy_joint_ids = torch.arange(2)
    env.explicit_pd_effort_control = native_go2
    velocities = torch.tensor(
        [[[0.0, 0.0]], [[4.0, -2.0]], [[-4.0, 3.0]], [[2.0, -1.0]], [[3.0, 1.0]]]
    )
    step = 0
    sampled_steps = []

    def fetch_state():
        sampled_steps.append(step)
        return {"qpos": torch.zeros(1, 2), "qvel": velocities[step]}

    def advance(dt, count, **kwargs):
        nonlocal step
        assert dt == 0.005 and count == 1
        step += 1
        if kwargs.get("after_substep") is not None:
            kwargs["after_substep"](dt)

    def update_control_state(self, **kwargs):
        current = fetch_state()["qvel"]
        self._joint_acceleration.copy_(
            (current - self._previous_joint_velocity) / self.step_dt
        )
        self._previous_joint_velocity.copy_(current)

    env.robot = SimpleNamespace(
        body_data=SimpleNamespace(fetch_state=fetch_state), set_qf=lambda *a, **kw: None
    )
    env.sim = SimpleNamespace(update=advance)
    sensor = Mock(requires_substep_update=True, cfg=SimpleNamespace(sample_phase=None))
    env.sensors = {"contacts": sensor}
    env._position_target = torch.zeros(1, 2)
    env._kp = torch.ones(2)
    env._kd = torch.ones(2)
    env._effort_limit = torch.full((2,), 100.0)
    env._velocity_limit = torch.full((2,), 30.0)
    env._applied_effort = torch.zeros(1, 2)
    env._previous_joint_velocity = torch.zeros(1, 2)
    env._previous_physics_joint_velocity = torch.zeros(1, 2)
    env._joint_acceleration = torch.zeros(1, 2)
    env._sample_reference_contacts = Mock()
    monkeypatch.setattr(
        EmbodiChainVelocityEnv, "_update_sim_state", update_control_state
    )
    env._advance_physics()
    sensor.begin_control_step.assert_called_once_with()
    assert sensor.update_physics_step.call_args_list == [call(0.005)] * 4
    assert sampled_steps == ([0, 1, 2, 3] if native_go2 else [3])
    assert env._sample_reference_contacts.call_args_list == (
        [call()] if native_go2 else [call(0.005)] * 4
    )
    torch.testing.assert_close(env._applied_effort, -velocities[3])
    env._update_sim_state()
    expected = [[150.0, 50.0]] if native_go2 else [[200.0, 400.0]]
    torch.testing.assert_close(env._joint_acceleration, torch.tensor(expected))


@pytest.mark.no_sim
def test_graph_motor_samples_substep_sensors() -> None:
    """Graph-driven motors preserve the sensor control-step lifecycle."""
    env = object.__new__(RoughVelocityEnv)
    env.sim_cfg = SimpleNamespace(physics_dt=0.005)
    env.cfg = SimpleNamespace(sim_steps_per_control=4)
    env._graph_motor = object()
    sensor = Mock(requires_substep_update=True, cfg=SimpleNamespace(sample_phase=None))
    scheduled = Mock(
        requires_substep_update=True, cfg=SimpleNamespace(sample_phase="physics")
    )
    env.sensors = {"contacts": sensor, "scheduled": scheduled}
    env._sample_reference_contacts = Mock()

    def advance(dt, count, *, after_substep=None, **kwargs):
        for _ in range(count):
            if after_substep is not None:
                after_substep(dt)

    env.sim = SimpleNamespace(update=advance)
    env._advance_physics()
    sensor.begin_control_step.assert_called_once_with()
    assert sensor.update_physics_step.call_args_list == [call(0.005)] * 4
    scheduled.begin_control_step.assert_not_called()
    scheduled.update_physics_step.assert_not_called()
    env._sample_reference_contacts.assert_called_once_with()


@pytest.mark.no_sim
def test_control_state_read_is_reused_by_reference_managers() -> None:
    """Acceleration and task managers consume one live read per physics frame."""
    env = object.__new__(RoughVelocityEnv)
    env._num_envs = 1
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env.sim_cfg = SimpleNamespace(physics_dt=0.005)
    env.cfg = SimpleNamespace(sim_steps_per_control=4, events=None)
    env._state_fields = frozenset({"joint_acc"})
    env.explicit_pd_effort_control = True
    env.policy_joint_ids = torch.arange(2)
    env.foot_link_ids = torch.arange(1)
    env.foot_link_names = ("foot",)
    env._reference_events_deferred = True
    env._height_scanner = None
    env._episode_step = torch.zeros(1, dtype=torch.long)
    env._global_control_step = 0
    env._gait_process = torch.zeros(1)
    env._gait_frequency = torch.zeros(1)
    env.command = torch.zeros(1, 3)
    env.reward_command = torch.zeros(1, 3)
    for name in (
        "_joint_acceleration",
        "_previous_joint_velocity",
        "_applied_effort",
        "locomotion_action",
        "last_locomotion_action",
    ):
        setattr(env, name, torch.zeros(1, 2))
    env._normal_history = torch.zeros(1, 3, 1, 3)
    for name in ("_air_time", "_contact_time", "_last_air_time"):
        setattr(env, name, torch.zeros(1, 1))
    velocity = torch.ones(1, 2)
    reads = []

    def fetch_state():
        reads.append(1)
        return dict(
            qpos=torch.zeros(1, 2),
            qvel=velocity.clone(),
            root_pose=torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]),
            root_lin_vel=torch.zeros(1, 3),
            root_ang_vel=torch.zeros(1, 3),
        )

    env.robot = SimpleNamespace(
        body_data=SimpleNamespace(
            fetch_state=fetch_state, body_link_lin_vel=torch.zeros(1, 1, 3)
        )
    )
    for frame in (1, 2):
        velocity.fill_(frame)
        env._update_sim_state()
        state = env.get_velocity_locomotion_state()
        assert len(reads) == frame
        torch.testing.assert_close(state.joint_vel, velocity)
        torch.testing.assert_close(state.joint_acc, torch.full((1, 2), 50.0))


@pytest.mark.no_sim
@pytest.mark.parametrize("task, dimension", [("g1_rough", 310)])
def test_rough_velocity_mdp_contracts_and_cached_constants(
    task: str, dimension: int
) -> None:
    """Verify observation clipping/scaling, termination, and cached reward parity."""
    config = load_config(task)
    n = 4
    dof = config.action_dim
    default_qpos = torch.tensor(config.default_joint_position, dtype=torch.float32)
    limits = torch.tensor(
        config.data["robot"]["soft_joint_pos_limits"], dtype=torch.float32
    )
    limit_term, limit_spec = next(
        (k, v)
        for k, v in config.data["rewards"].items()
        if v["function"] == "joint_pos_limits"
    )
    term_penalty = next(
        k for k, v in config.data["rewards"].items() if v["function"] == "is_terminated"
    )
    limit_joint = limit_spec["joint_ids"][0]
    joint_pos = default_qpos.repeat(n, 1)
    joint_pos[1, limit_joint] = limits[limit_joint, 1] + 0.15
    illegal = torch.zeros((n, 3, 2, 3), dtype=torch.float32)
    illegal[2, 1, 0, 2] = 2.5
    foot_force = torch.zeros((n, 3, 2, 3), dtype=torch.float32)
    foot_force[1, 0, 0, 2] = 5.0
    state = RoughVelocityState(
        base_lin_vel_b=torch.tensor(
            [[0.5, 0.0, 0.0], [0.2, -0.1, 0.3], [0.0, 0.0, 0.0], [0.4, 0.1, -0.2]]
        ),
        base_ang_vel_b=torch.tensor(
            [[0.0, 0.0, 0.3], [0.2, -0.1, 0.0], [0.0, 0.0, 0.0], [0.1, 0.1, -0.2]]
        ),
        projected_gravity_b=torch.tensor(
            [[0.0, 0.0, -1.0], [0.1, -0.1, -0.99], [0.0, 0.0, -1.0], [0.2, 0.0, -0.98]]
        ),
        base_lin_vel_yaw=torch.tensor(
            [[0.5, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, 0.1, 0.0]]
        ),
        base_ang_vel_w=torch.tensor(
            [[0.0, 0.0, 0.3], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0], [0.0, 0.0, -0.2]]
        ),
        command=torch.tensor(
            [[0.5, 0.0, 0.3], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, 0.1, -0.2]]
        ),
        joint_pos=joint_pos,
        joint_vel=torch.full((n, dof), 0.25),
        joint_acc=torch.full((n, dof), 1.5),
        applied_torque=torch.full((n, dof), 2.0),
        action=torch.full((n, dof), 0.5),
        previous_action=torch.full((n, dof), 0.1),
        foot_vel_w=torch.tensor([[[0.2, 0.1, 0.0], [0.0, 0.0, 0.0]]]).repeat(n, 1, 1),
        foot_force_history=foot_force,
        current_air_time=torch.tensor(
            [[0.3, 0.0], [0.0, 0.2], [0.1, 0.1], [0.25, 0.0]]
        ),
        current_contact_time=torch.tensor(
            [[0.0, 0.2], [0.02, 0.0], [0.0, 0.0], [0.0, 0.15]]
        ),
        last_air_time=torch.full((n, 2), 0.35),
        illegal_force_history=illegal,
        height_scan=torch.linspace(-2.0, 2.0, n * 187).reshape(n, 187),
        episode_step=torch.tensor([10, 20, 30, 1000]),
        root_height=torch.full((n,), 0.78),
    )
    noise = {"height_scan": torch.full((n, 187), 0.05)}
    constants = RoughVelocityConstants.from_config(config, state.joint_pos)
    obs_uncached = build_observation(config, state, noise=noise, constants=None)
    obs_cached = build_observation(config, state, noise=noise, constants=constants)
    assert obs_uncached.shape == (n, dimension)
    torch.testing.assert_close(obs_cached, obs_uncached, rtol=0, atol=0)
    # Height scan clips to [-1.0, 1.0] before scaling.
    assert obs_uncached[:, -187:].abs().max().item() <= 1.0 + 1e-6

    terminated, truncated = compute_termination(config, state)
    assert terminated.tolist() == [False, False, True, False]
    assert truncated.tolist() == [False, False, False, True]

    rew_uncached = compute_rewards(config, state, terminated, constants=None)
    rew_cached = compute_rewards(config, state, terminated, constants=constants)
    assert set(rew_uncached.raw_terms) == set(config.data["rewards"])
    for name in config.data["rewards"]:
        torch.testing.assert_close(
            rew_cached.raw_terms[name], rew_uncached.raw_terms[name], rtol=0, atol=0
        )
    expected_total = sum(
        rew_uncached.raw_terms[name]
        * config.data["rewards"][name]["weight"]
        * config.control_dt
        for name in config.data["rewards"]
    )
    torch.testing.assert_close(rew_uncached.total, expected_total, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rew_cached.total, rew_uncached.total, rtol=0, atol=0)
    assert rew_uncached.raw_terms[limit_term][1].item() == pytest.approx(0.15)
    assert rew_uncached.raw_terms[term_penalty][2].item() == 1.0


@pytest.mark.no_sim
@pytest.mark.parametrize("task", ["g1_rough"])
def test_reference_action_retains_large_policy_output(task: str) -> None:
    """Outputs above one must reach the reference offset mapping unchanged."""
    config = load_config(task)
    action = torch.full((2, config.action_dim), 3.0)
    target = action_target(config, action)
    expected = torch.tensor(config.default_joint_position) + 3 * torch.tensor(
        config.action_scale
    )
    torch.testing.assert_close(target, expected.expand_as(target))


@pytest.mark.no_sim
def test_motor_brakes_at_overspeed() -> None:
    """The four-quadrant envelope retains opposing torque beyond free speed."""
    result = dc_motor_effort(
        torch.tensor([100.0, 100.0, -100.0, -100.0]),
        torch.tensor([0.0, 30.0, -30.0, -90.0]),
        torch.tensor(20.0),
        torch.tensor(30.0),
        torch.tensor(20.0),
    )
    torch.testing.assert_close(result, torch.tensor([20.0, 0.0, 0.0, 20.0]))


@pytest.mark.no_sim
def test_contact_transition_keeps_elapsed_air_and_contact_time() -> None:
    """Landing and liftoff include the elapsed sensor interval in the last mode."""
    air = torch.tensor([[0.1, 0.0]])
    contact = torch.tensor([[0.0, 0.2]])
    last_air = torch.zeros_like(air)
    last_contact = torch.zeros_like(air)
    update_contact_times(
        torch.tensor([[[0.0, 0.0, 0.00001], [0.0, 0.0, 0.0]]]),
        0.02,
        air,
        contact,
        last_air,
        last_contact,
    )
    torch.testing.assert_close(air, torch.tensor([[0.0, 0.02]]))
    torch.testing.assert_close(contact, torch.tensor([[0.02, 0.0]]))
    torch.testing.assert_close(last_air, torch.tensor([[0.12, 0.0]]))
    torch.testing.assert_close(last_contact, torch.tensor([[0.0, 0.22]]))


@pytest.mark.no_sim
@pytest.mark.parametrize(
    ("renderer", "demand", "omit", "expected_renders"),
    [
        ("no-render", False, True, 0),
        ("hybrid", False, True, 1),
        ("hybrid", True, True, 1),
        ("no-render", True, True, 1),
        ("no-render", None, True, 1),
        ("no-render", False, False, 1),
    ],
)
def test_ground_replacement_updates_declared_geometry(
    renderer: str, demand: bool | None, omit: bool, expected_renders: int
) -> None:
    """Retain physical geometry across render modes and repeated declarations."""
    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg()
    sim.sim_config.render_cfg.renderer = renderer
    sim._requires_native_renderer = demand
    sim._spawn_scene = Mock()
    sim._spawn_scene.builder.is_finalized = False
    sim._spawn_scene.handles.return_value = ()
    geometry = GeometryDesc.plane(10.0)
    collision = CollisionDesc.from_geometry(geometry)
    collision.render_source_index = 0
    sim._spawn_default_plane_descriptor = ObjectDesc(
        name="ground",
        renders=[RenderDesc.from_geometry(geometry)],
        collisions=[collision],
    )
    replacement = GeometryDesc.mesh(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1]], dtype=np.float32),
        triangles=np.array([[0, 1, 2]], dtype=np.int32),
    )
    settings = NewtonCollisionDesc(
        convert_to_heightfield=True, heightfield_resolution=0.1
    )
    sim.configure_ground_plane_collision(
        newton=settings, geometry=replacement, omit_unused_visual=omit
    )
    sim._spawn_scene.remove.assert_called_once_with("default_plane")
    kind, uid, actual = sim._spawn_scene.declare.call_args.args
    assert (kind, uid) == ("rigid_object", "default_plane")
    assert len(actual.renders) == expected_renders
    assert actual.collisions[0].render_source_index == (0 if expected_renders else None)
    assert (
        actual.collisions[0].enable_collision
        and actual.collisions[0].newton is settings
    )
    assert actual.collisions[0].geometry_type == replacement.geometry_type
    np.testing.assert_array_equal(actual.collisions[0].vertices, replacement.vertices)
    if expected_renders:
        np.testing.assert_array_equal(
            actual.renders[0].triangles, replacement.triangles
        )
    # A later declaration can request the visual again before prepare().
    sim.configure_ground_plane_collision(newton=settings)
    restored = sim._spawn_scene.declare.call_args.args[2]
    np.testing.assert_array_equal(restored.renders[0].triangles, replacement.triangles)
    assert restored.collisions[0].render_source_index == 0
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(is_finalized=True, result=object())
    )
    with pytest.raises(RuntimeError, match="before prepare"):
        sim.configure_ground_plane_collision(enabled=False)


@pytest.mark.no_sim
def test_remove_ground_plane_before_prepare() -> None:
    """Remove the default ground plane cleanly before prepare and guard post-prepare calls."""
    from unittest.mock import MagicMock

    sim = object.__new__(SimulationManager)
    sim.sim_config = SimulationManagerCfg()
    for key in (
        "_lights",
        "_sensors",
        "_robots",
        "_rigid_objects",
        "_rigid_object_groups",
        "_deformable_objects",
        "_fluid_objects",
        "_articulations",
    ):
        setattr(sim, key, {})
    assert sim.asset_uids == ["default_plane"]
    scene = MagicMock()
    scene.builder.is_finalized = False
    scene.handles.return_value = ()
    scene.__contains__.return_value = True
    sim._spawn_scene = scene
    sim._spawn_default_plane_descriptor = object()
    sim.remove_ground_plane()
    scene.remove.assert_called_once_with("default_plane")
    assert sim._spawn_default_plane_descriptor is None
    assert sim.asset_uids == []

    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(is_finalized=True, result=object())
    )
    with pytest.raises(RuntimeError, match="before prepare"):
        sim.remove_ground_plane()


@pytest.mark.no_sim
def test_load_rough_env_cfg_resolves_training_and_evaluation_bundles(
    tmp_path: Path,
) -> None:
    """Resolve explicit G1 asset bundles for evaluation and training modes."""
    (tmp_path / "g1.usda").write_text("#usda 1.0\n")
    np.savez(
        tmp_path / "terrain.npz",
        vertices=np.zeros((3, 3), dtype=np.float32),
        triangles=np.array([[0, 1, 2]], dtype=np.int32),
        resolution=np.float32(0.1),
    )
    (tmp_path / "terrain.json").write_text(
        json.dumps(
            {
                "env_origins": [[1.0, 2.0, 0.5]],
                "terrain_origins": [[[0.0, 0.0, 0.0]]],
                "max_init_terrain_level": 0,
                "generator": {"size": [8.0, 8.0]},
            }
        )
    )
    eval_cfg = load_rough_env_cfg("g1", tmp_path, num_envs=2, seed=7)
    assert eval_cfg.num_envs == 2
    assert eval_cfg.seed == 7
    assert eval_cfg.extensions["deterministic_reset"] is True
    assert eval_cfg.extensions["origin"] == [1.0, 2.0, 0.5]

    train_cfg = load_rough_env_cfg(
        "g1", tmp_path, num_envs=4, training_randomization=True
    )
    assert train_cfg.extensions["randomization"] is True
    assert train_cfg.extensions["omit_unused_terrain_visual"] is True
    assert (
        train_cfg.sim_cfg.physics_cfg.solver_cfg["request_body_acceleration"] is False
    )
    assert "terrain_origins" in train_cfg.extensions["terrain_course"]

    robot = load_config("g1_rough").data["robot"]
    for field, reference in (
        ("stiffness", "stiffness"),
        ("damping", "damping"),
        ("armature", "armature"),
        ("max_effort", "effort_limit"),
        ("max_velocity", "velocity_limit"),
    ):
        by_joint = dict(
            _joint_property_matches(
                getattr(train_cfg.robot.joint_drive_props, field),
                robot["joint_names"],
                property_name=field,
                control_parts=train_cfg.robot.control_parts,
            )
        )
        assert [by_joint[name] for name in robot["joint_names"]] == pytest.approx(
            robot[reference]
        )


@pytest.mark.no_sim
def test_height_scanner_keeps_yaw_frame_and_xy_order() -> None:
    """Check all 187 rays against an analytic inclined plane after a yaw rotation."""
    vertices = np.array(
        [[-5, -5, -1.5], [5, -5, -0.5], [5, 5, 1.5], [-5, 5, 0.5]], dtype=np.float32
    )
    scanner = HeightScanner(
        vertices,
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        1,
        torch.device("cpu"),
    )
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 2**-0.5, 2**-0.5]])
    result = scanner.compute(pose)
    x, y = torch.meshgrid(
        torch.arange(-0.8, 0.8 + 1e-9, 0.1),
        torch.arange(-0.5, 0.5 + 1e-9, 0.1),
        indexing="xy",
    )
    expected = 0.5 + 0.1 * y.flatten() - 0.2 * x.flatten()
    torch.testing.assert_close(result[0], expected, atol=5e-6, rtol=0)


@pytest.mark.no_sim
def test_height_scanner_queries_physics_heightfield_instead_of_source_mesh() -> None:
    """Read the collision surface when its height differs from the source mesh."""
    import newton

    heightfield = newton.Heightfield(
        data=np.ones((3, 3), dtype=np.float32),
        nrow=3,
        ncol=3,
        hx=2.0,
        hy=2.0,
        min_z=1.0,
        max_z=1.0,
    )
    builder = newton.ModelBuilder()
    builder.add_shape_heightfield(heightfield=heightfield)
    model = builder.finalize(device="cpu")
    # The source mesh is at z=0; the collision heightfield is at z=1 m.
    vertices = np.array(
        [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], dtype=np.float32
    )
    scanner = HeightScanner(
        vertices,
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        1,
        torch.device("cpu"),
        physics_model=model,
        physics_state=model.state(),
    )
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
    expected = torch.full((1, 187), -0.5)  # torso_z - terrain_z - 0.5 m
    torch.testing.assert_close(scanner.compute(pose), expected, atol=5e-6, rtol=0)


@pytest.mark.no_sim
def test_contact_impulse_uses_internal_solver_interval() -> None:
    """0.025 N s from a 2.5 ms solver interval is 10 N; invalid slots stay zero."""
    env = object.__new__(RoughVelocityEnv)
    env._num_envs = 1
    env._device = torch.device("cpu")
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env.sim_cfg = SimpleNamespace(
        physics_dt=0.005, physics_cfg=SimpleNamespace(num_substeps=2)
    )
    env.cfg = SimpleNamespace(sim_cfg=env.sim_cfg, sim_steps_per_control=4)
    data = {
        "user_ids": torch.tensor([[[0, 1], [0, 1]]]),
        "is_valid": torch.tensor([[True, False]]),
        "normal": torch.tensor([[[0.0, 0.0, 1.0], [float("nan"), 0.0, 0.0]]]),
        "impulse": torch.tensor([[0.025, float("nan")]]),
    }
    env._reference_sensor = SimpleNamespace(update=lambda: None, get_data=lambda: data)
    env._sorted_keys = torch.tensor([1])
    env._sorted_rows = torch.tensor([0])
    env._normal_force = torch.zeros(1, 1, 3)
    env._normal_history = torch.zeros(1, 3, 1, 3)
    env._air_time = torch.zeros(1, 1)
    env._contact_time = torch.zeros(1, 1)
    env._last_air_time = torch.zeros(1, 1)
    env._last_contact_time = torch.zeros(1, 1)
    env._sample_reference_contacts()
    torch.testing.assert_close(env._normal_force, torch.tensor([[[0.0, 0.0, 10.0]]]))
    torch.testing.assert_close(env._contact_time, torch.tensor([[0.02]]))


@pytest.mark.no_sim
def test_rough_curriculum_updates_and_preserves_untouched_rows() -> None:
    """Verify promotion, demotion, floor/overflow bounds, and row isolation."""
    rows, cols = 5, 3
    grid_x, grid_y = torch.meshgrid(
        torch.arange(rows, dtype=torch.float32) * 10.0,
        torch.arange(cols, dtype=torch.float32) * 10.0,
        indexing="ij",
    )
    origins = torch.stack((grid_x, grid_y, torch.zeros_like(grid_x)), dim=-1)
    curriculum = TerrainCurriculum(
        origins, 6, 2, 8.0, 20.0, torch.Generator().manual_seed(7)
    )
    assert curriculum.types.tolist() == [0, 0, 1, 1, 2, 2]
    assert int(curriculum.levels.min()) >= 0 and int(curriculum.levels.max()) <= 2

    curriculum.levels[:] = torch.tensor([2, 2, 2, 0, 4, 3])
    curriculum.env_origins.copy_(origins[curriculum.levels, curriculum.types])
    before_levels = curriculum.levels.clone()
    before_origins = curriculum.env_origins.clone()

    # Selected rows [0, 1, 2, 3, 4]; row 5 is untouched:
    # - row 0: distance 5.0 > 4.0 -> promote 2 -> 3
    # - row 1: distance 1.0 < 0.4 * 20 * 0.5 = 4.0 -> demote 2 -> 1
    # - row 2: distance 3.0 in [2.0, 4.0] (cmd=0.2 -> threshold 2.0) -> stay 2
    # - row 3: level 0 demotion clamps at 0
    # - row 4: level 4 promotion overflows max_level=5 -> wraps into [0, 4]
    positions = curriculum.env_origins.clone()
    positions[0, 0] += 5.0
    positions[1, 0] += 1.0
    positions[2, 0] += 3.0
    positions[3, 0] += 0.5
    positions[4, 0] += 5.0
    commands = torch.tensor(
        [
            [0.4, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.8, 0.0, 0.0],
        ]
    )
    selected = torch.tensor([0, 1, 2, 3, 4])
    curriculum.update(selected, positions, commands)

    assert curriculum.levels[:4].tolist() == [3, 1, 2, 0]
    assert 0 <= int(curriculum.levels[4]) < rows
    assert int(curriculum.levels[5]) == int(before_levels[5])
    torch.testing.assert_close(curriculum.env_origins[5], before_origins[5])
    torch.testing.assert_close(
        curriculum.env_origins[selected],
        origins[curriculum.levels[selected], curriculum.types[selected]],
    )


@pytest.mark.no_sim
def test_rough_reset_curriculum_uses_terminal_step_command(monkeypatch) -> None:
    """A timeout must use the terminal pose and its reward command."""
    origins = torch.zeros((10, 1, 3))
    curriculum = TerrainCurriculum(
        origins, 1, 5, 8.0, 20.0, torch.Generator().manual_seed(42)
    )
    curriculum.levels[:] = 3
    env = object.__new__(RoughVelocityEnv)
    env._device = torch.device("cpu")
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env._num_envs = 1
    env._elapsed_steps = torch.ones(1, dtype=torch.long)
    env.episode_context = EpisodeContext(1)
    env._profiler = SimpleNamespace(section=lambda *args, **kwargs: nullcontext())
    env.is_task_success = lambda: torch.zeros(1, dtype=torch.bool)
    env.sensors = {}
    env._detached_uids_for_reset = ()
    env._reference_terrain_course = curriculum
    env.robot = SimpleNamespace(
        body_data=SimpleNamespace(
            root_pose=torch.tensor([[2.0, 0.0, 0.74, 0.0, 0.0, 0.0, 1.0]])
        )
    )
    env.reward_command = torch.tensor([[0.4, 0.0, 0.0]])
    env.command = torch.tensor([[0.1, 0.0, 0.0]])

    def reset_objects_state(**kwargs):
        env.robot.body_data.root_pose[0, 0] = 6.0

    env.sim.reset_objects_state = reset_objects_state

    class ResetRecorded(Exception):
        pass

    def stop_after_curriculum(self, *args, **kwargs):
        raise ResetRecorded

    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    monkeypatch.setattr(
        EmbodiChainVelocityEnv, "_before_episode_reset", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        EmbodiChainVelocityEnv, "_initialize_episode", stop_after_curriculum
    )
    with pytest.raises(ResetRecorded):
        env.reset(options={"reset_ids": [0]})
    # Two meters is below the old command's four-meter threshold; the next
    # command's one-meter threshold would incorrectly keep the level unchanged.
    assert curriculum.levels.item() == 2


@pytest.mark.no_sim
def test_reference_step_orders_events_after_rewards_and_resets(monkeypatch) -> None:
    """Commands and pushes must precede only the returned observation."""
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    events = []
    env = object.__new__(RoughVelocityEnv)

    def parent_step(self, action, **kwargs):
        self._advance_command_timer()
        self._update_heading_commands()
        events.extend(["rewards", "reset"])
        return (
            {},
            torch.ones(1),
            torch.zeros(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
            {},
        )

    monkeypatch.setattr(EmbodiChainVelocityEnv, "step", parent_step)
    monkeypatch.setattr(
        EmbodiChainVelocityEnv,
        "_advance_command_timer",
        lambda self: events.append("commands"),
    )
    monkeypatch.setattr(
        EmbodiChainVelocityEnv,
        "_update_heading_commands",
        lambda self: events.append("heading"),
    )
    monkeypatch.setattr(
        RoughVelocityEnv,
        "_apply_reference_interval_events",
        lambda self: events.append("push"),
    )
    monkeypatch.setattr(
        RoughVelocityEnv,
        "get_obs",
        lambda self, **kwargs: events.append("observation") or {},
    )
    env.step(torch.zeros(1, 37))
    assert events == ["rewards", "reset", "commands", "heading", "push", "observation"]
    assert not env._reference_events_deferred


@pytest.mark.no_sim
@pytest.mark.parametrize("recording", [False, True])
@pytest.mark.parametrize("task_managers", [False, True])
def test_training_step_defers_only_unused_observations(
    monkeypatch, recording, task_managers
) -> None:
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    env = object.__new__(RoughVelocityEnv)
    env.cfg = SimpleNamespace(events=SimpleNamespace())
    env._num_envs = 2
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env.event_manager = SimpleNamespace(available_modes=[])
    env.rollout_buffer = object() if recording else None
    env.dataset_manager = None
    env._traj_buffer = None
    env._reference_task_managers_only = task_managers
    calls = []
    raw_reads = []
    generator = torch.Generator().manual_seed(42)

    def observe(self, **kwargs):
        calls.append("observe")
        noise = torch.rand(2, 3, generator=generator)
        return {"policy": torch.ones(2, 3) + noise}

    def raw_observe(self, **kwargs):
        raw_reads.append(True)
        return observe(self, **kwargs)

    def parent_step(self, action, **kwargs):
        self.get_obs()
        self.get_obs()
        return (
            {},
            torch.ones(2),
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.bool),
            {},
        )

    monkeypatch.setattr(EmbodiChainVelocityEnv, "get_obs", raw_observe)
    monkeypatch.setattr(
        RoughVelocityEnv, "_extend_obs", lambda self, obs, **kwargs: observe(self)
    )
    monkeypatch.setattr(EmbodiChainVelocityEnv, "step", parent_step)
    monkeypatch.setattr(RoughVelocityEnv, "_advance_command_timer", lambda self: None)
    monkeypatch.setattr(RoughVelocityEnv, "_update_heading_commands", lambda self: None)
    monkeypatch.setattr(
        RoughVelocityEnv, "_apply_reference_interval_events", lambda self: None
    )

    obs, *_ = env.step(torch.zeros(2, 12), policy_observations_only=True)

    expected_generator = torch.Generator().manual_seed(42)
    if recording or not task_managers:
        # The parent step materializes two intermediate observation frames.
        for _ in range(2):
            torch.rand(2, 3, generator=expected_generator)
    expected = torch.ones(2, 3) + torch.rand(2, 3, generator=expected_generator)
    torch.testing.assert_close(obs["policy"], expected, rtol=0, atol=0)
    assert torch.equal(generator.get_state(), expected_generator.get_state())
    assert len(calls) == (3 if recording or not task_managers else 1)
    assert len(raw_reads) == (3 if recording or not task_managers else 0)
    assert not env._reference_defer_observations


@pytest.mark.no_sim
@pytest.mark.parametrize("task", ["g1_rough"])
def test_reference_reset_writes_once_and_preserves_sampled_state(monkeypatch, task):
    """Deferred parent writes preserve final states, RNG and untouched rows."""
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    monkeypatch.setattr(EmbodiedEnv, "_initialize_episode", lambda *a, **kw: None)
    config = load_config(task)
    rows = torch.tensor([1, 3])

    def make_env(legacy: bool):
        env = object.__new__(RoughVelocityEnv)
        env._device = torch.device("cpu")
        env._num_envs = 4
        env.sim = SimpleNamespace(device=env._device)
        env.cfg = SimpleNamespace(deterministic_reset=False)
        env.velocity_task_config = config
        env.policy_joint_ids = torch.arange(config.action_dim)
        env._reference_terrain_course = None
        env._reference_initial_states = None
        env._reference_events_deferred = False
        env._locomotion_generator = torch.Generator().manual_seed(42)
        env.command = torch.ones((4, 3))
        env.reward_command = torch.zeros((4, 3))
        env._resample_commands = lambda ids: env.command.__setitem__(
            ids, torch.rand((len(ids), 3), generator=env._locomotion_generator)
        )
        env._update_heading_commands = lambda: None
        for name in (
            "_episode_step",
            "_previous_joint_velocity",
            "_joint_acceleration",
            "_previous_root_velocity_w",
            "_root_acceleration_w",
            "_filtered_base_lin_vel_b",
            "_filtered_base_ang_vel_b",
            "_foot_peak_height",
            "_foot_swing_height_cost",
            "_position_target",
            "_normal_force",
            "_normal_history",
            "_air_time",
            "_contact_time",
            "_last_air_time",
            "_last_contact_time",
            "_applied_effort",
            "_previous_physics_joint_velocity",
            "_push_remaining",
        ):
            setattr(
                env,
                name,
                (
                    torch.zeros((4, config.action_dim))
                    if name == "_position_target"
                    else torch.zeros(4)
                ),
            )
        pose = torch.zeros((4, 7))
        pose[:, 6] = 1
        writes = []

        def set_state(**fields):
            writes.append(
                {
                    k: v.clone() if isinstance(v, torch.Tensor) else v
                    for k, v in fields.items()
                }
            )
            pose[fields["env_ids"]] = fields["root_pose"]

        env.robot = SimpleNamespace(
            set_state=set_state, body_data=SimpleNamespace(root_pose=pose)
        )
        if legacy:

            def parent_write(ids, root_pose, joints):
                env._reference_reset_pose = root_pose.clone()
                EmbodiChainVelocityEnv._write_episode_initial_state(
                    env, ids, root_pose, joints
                )

            env._write_episode_initial_state = parent_write
        return env, writes

    legacy, old_writes = make_env(True)
    current, new_writes = make_env(False)
    legacy._initialize_episode(rows)
    current._initialize_episode(rows)
    assert len(old_writes) == 2
    assert len(new_writes) == 1
    for name, value in old_writes[-1].items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(new_writes[-1][name], value, rtol=0, atol=0)
        else:
            assert new_writes[-1][name] == value
    assert torch.equal(
        current._locomotion_generator.get_state(),
        legacy._locomotion_generator.get_state(),
    )
    torch.testing.assert_close(
        current.robot.body_data.root_pose[[0, 2]],
        torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).expand(2, -1),
    )


@pytest.mark.gpu
@pytest.mark.no_sim
def test_height_scanner_graph_replays_changed_poses() -> None:
    """Captured rays read current poses and match the eager physics query."""
    import newton
    import warp as wp

    device = torch.device("cuda:0")
    vertices = np.array(
        [[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], dtype=np.float32
    )
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    builder = newton.ModelBuilder()
    builder.add_shape_plane()
    model = builder.finalize(str(device))
    state = model.state()
    scanner = HeightScanner(
        vertices, triangles, 2, device, physics_model=model, physics_state=state
    )
    previous = None
    graph = None
    for shift in (-0.07, 0.0, 0.11):
        pose = torch.tensor(
            [[shift, 0, 0.8 + shift, 0, 0, 0, 1], [0, shift, 1.1 + shift, 0, 0, 0, 1]],
            device=device,
        )
        captured = scanner.compute(pose).clone()
        torch.cuda.synchronize()
        if graph is None:
            graph = scanner._graph
        assert graph is not None and scanner._graph is graph
        with wp.ScopedStream(scanner._scan_stream):
            scanner._compute_height()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, scanner.height, rtol=0, atol=0)
        assert bool(torch.isfinite(captured).all())
        if previous is not None:
            assert not torch.equal(captured, previous)
        previous = captured


@pytest.mark.no_sim
def test_curriculum_checkpoint_restores_assignments_and_rejects_other_maps() -> None:
    origins = torch.arange(36, dtype=torch.float32).reshape(4, 3, 3)

    def make(count=6):
        return TerrainCurriculum(
            origins.clone(), count, 3, 8.0, 20.0, torch.Generator().manual_seed(4)
        )

    source = make()
    source.levels.fill_(3)
    source.env_origins.copy_(source.origins[source.levels, source.types])
    saved = source.state_dict()
    target = make()
    target.load_state_dict(saved)
    torch.testing.assert_close(target.levels, source.levels)
    torch.testing.assert_close(target.env_origins, source.env_origins)
    torch.testing.assert_close(
        target.generator.get_state(), source.generator.get_state()
    )
    with pytest.raises(ValueError, match="instance count"):
        make(3).load_state_dict(saved)
    different_map = make()
    different_map.origins.add_(1)
    with pytest.raises(ValueError, match="map differs"):
        different_map.load_state_dict(saved)
    env = SimpleNamespace(
        _reference_terrain_course=target, num_envs=6, device=torch.device("cpu")
    )
    env.validate_training_state = (
        lambda state: RoughVelocityEnv.validate_training_state(env, state)
    )
    RoughVelocityEnv.load_training_state(env, {"terrain_course": saved})
    assert env._reference_resume_reset.all()

    before = target.state_dict()
    invalid = {**saved, "levels": torch.full_like(saved["levels"], -1)}
    with pytest.raises(ValueError, match="out of range"):
        env.validate_training_state({"terrain_course": invalid})
    for key, value in before.items():
        torch.testing.assert_close(value, target.state_dict()[key], rtol=0, atol=0)


@pytest.mark.no_sim
@pytest.mark.gpu
def test_velocity_push_updates_only_selected_frame_vectors():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    import dataclasses

    env = object.__new__(RoughVelocityEnv)
    env.sim = SimpleNamespace(device=torch.device("cuda"))
    env._reference_policy_observations_only = True
    quat = torch.zeros((5, 7), device=env.device)
    quat[:, 6] = 1
    env.robot = SimpleNamespace(
        root_link_name="base",
        body_data=SimpleNamespace(is_newton_backend=True, root_pose=quat),
    )
    env.foot_link_names = ("foot",)
    state = RoughVelocityState(
        **{
            field.name: torch.zeros((5, 3), device=env.device)
            for field in dataclasses.fields(RoughVelocityState)
        }
    )
    rows = torch.tensor([3, 1], device=env.device)
    velocity = torch.arange(12, dtype=torch.float32, device=env.device).reshape(2, 6)
    result = env._state_after_velocity_push(state, rows, velocity)
    expected = torch.zeros_like(state.base_lin_vel_b)
    expected[rows] = velocity[:, :3]
    for field in dataclasses.fields(state):
        old, new = getattr(state, field.name), getattr(result, field.name)
        if field.name in ("base_lin_vel_b", "base_lin_vel_yaw"):
            torch.testing.assert_close(new, expected)
            assert not old.count_nonzero()
        else:
            assert new is old
    env.foot_link_names = ("base",)
    assert env._state_after_velocity_push(state, rows, velocity) is None


@pytest.mark.no_sim
@pytest.mark.parametrize("has_course", [False, True])
def test_reset_returns_recorder_receipts_after_terrain_update(monkeypatch, has_course):
    from embodichain.extensions.tasks.locomotion.velocity._embodichain import (
        EmbodiChainVelocityEnv,
    )

    reports = {1: {"persistence": {"dataset": ["record-1"]}}}
    parent = Mock(return_value=reports)
    monkeypatch.setattr(EmbodiChainVelocityEnv, "_before_episode_reset", parent)
    env = object.__new__(RoughVelocityEnv)
    env._reference_terrain_course = Mock() if has_course else None
    env._elapsed_steps = torch.tensor([0, 4])
    env.robot = SimpleNamespace(body_data=SimpleNamespace(root_pose=torch.zeros(2, 7)))
    env.reward_command = torch.zeros(2, 3)
    rows = torch.tensor([1])
    assert env._before_episode_reset(rows, save_data=True) is reports
    parent.assert_called_once_with(rows, save_data=True)
    if has_course:
        assert env._reference_terrain_course.update.call_args.args[0].tolist() == [1]


@pytest.mark.no_sim
def test_substep_contact_sampling_tracks_5ms_pulses_and_0n_timer_threshold() -> None:
    """Implicit-drive tasks sample 3-frame history and >0 N timers every 5 ms."""
    config = load_config("g1_rough")
    num_envs = 5
    # Tracked bodies: [left_foot (0), right_foot (1), torso (2)]
    num_bodies = 3
    solver_dt = 0.0025
    env = object.__new__(RoughVelocityEnv)
    env._num_envs = num_envs
    env._device = torch.device("cpu")
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env.sim_cfg = SimpleNamespace(
        physics_dt=0.005, physics_cfg=SimpleNamespace(num_substeps=2)
    )
    env.cfg = SimpleNamespace(sim_cfg=env.sim_cfg, sim_steps_per_control=4)
    env.velocity_task_config = config
    env.explicit_pd_effort_control = False
    env._graph_motor = None
    env.policy_joint_ids = torch.arange(config.action_dim)
    env.sensors = {}
    env._position_target = torch.zeros(num_envs, config.action_dim)
    env._kp = torch.ones(config.action_dim)
    env._kd = torch.ones(config.action_dim)
    env._effort_limit = torch.full((config.action_dim,), 100.0)
    env._velocity_limit = torch.full((config.action_dim,), 30.0)
    env._applied_effort = torch.zeros(num_envs, config.action_dim)
    env._previous_physics_joint_velocity = torch.zeros(num_envs, config.action_dim)
    env.robot = SimpleNamespace(
        body_data=SimpleNamespace(
            fetch_state=lambda: {
                "qpos": torch.zeros(num_envs, config.action_dim),
                "qvel": torch.zeros(num_envs, config.action_dim),
            }
        )
    )

    actor_ids = torch.arange(1, num_bodies + 1, dtype=torch.long).repeat(num_envs, 1)
    tracked_keys = (
        torch.arange(num_envs, dtype=torch.long)[:, None] * (2**32) + actor_ids
    ).flatten()
    env._sorted_keys, env._sorted_rows = tracked_keys.sort()
    env._normal_force = torch.zeros(num_envs, num_bodies, 3)
    env._normal_history = torch.zeros(num_envs, 3, num_bodies, 3)
    env._air_time = torch.full((num_envs, num_bodies), 0.010)
    env._contact_time = torch.zeros(num_envs, num_bodies)
    env._last_air_time = torch.zeros(num_envs, num_bodies)
    env._last_contact_time = torch.zeros(num_envs, num_bodies)

    # Per-5ms normal forces along +z (N), shape: (4 steps, num_envs, num_bodies)
    # Env 0: 0.5 N foot pulse at 5 ms -> timer must treat >0 N as contact (5 ms), not 1 N.
    # Env 1: 2.0 N torso pulse at 5 ms only -> exits 3-frame history by 20 ms (not terminated).
    # Env 2: 2.0 N torso pulse at 10 ms only -> remains in 3-frame history at 20 ms (terminated).
    # Env 3: left foot strikes at 10 ms (10 N), stays at 15 ms (10 N), lifts off at 20 ms (0 N).
    # Env 4: zero contact force, timeout episode step.
    forces_z = torch.zeros(4, num_envs, num_bodies)
    forces_z[0, 0, 0] = 0.5
    forces_z[0, 1, 2] = 2.0
    forces_z[1, 2, 2] = 2.0
    forces_z[1, 3, 0] = 10.0
    forces_z[2, 3, 0] = 10.0

    current_step = [-1]

    def get_data():
        step = current_step[0]
        fz = forces_z[step]
        user_ids = torch.zeros(num_envs, num_bodies, 2, dtype=torch.int32)
        user_ids[:, :, 1] = actor_ids.to(torch.int32)
        normal = torch.zeros(num_envs, num_bodies, 3)
        normal[:, :, 2] = 1.0
        return {
            "user_ids": user_ids,
            "is_valid": fz > 0.0,
            "normal": normal,
            "impulse": fz * solver_dt,
        }

    env._reference_sensor = SimpleNamespace(
        requires_substep_update=False,
        update=lambda: None,
        get_data=get_data,
    )

    snapshots = []
    orig_sample = env._sample_reference_contacts

    def record_sample(elapsed=None):
        orig_sample(elapsed)
        snapshots.append(
            {
                "elapsed": elapsed,
                "history": env._normal_history.clone(),
                "air": env._air_time.clone(),
                "contact": env._contact_time.clone(),
                "last_air": env._last_air_time.clone(),
                "last_contact": env._last_contact_time.clone(),
            }
        )

    env._sample_reference_contacts = record_sample

    def advance(dt, count, **kwargs):
        assert dt == 0.005 and count == 1
        current_step[0] += 1

    env.sim = SimpleNamespace(device=torch.device("cpu"), update=advance)
    env._advance_physics()

    assert len(snapshots) == 4
    assert [snap["elapsed"] for snap in snapshots] == [0.005] * 4

    # 5 ms boundary: Env 0 (0.5 N) transitions from 10 ms air -> 5 ms contact, last_air = 15 ms.
    torch.testing.assert_close(
        snapshots[0]["contact"][0, 0], torch.tensor(0.005), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        snapshots[0]["air"][0, 0], torch.tensor(0.0), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        snapshots[0]["last_air"][0, 0], torch.tensor(0.015), atol=1e-6, rtol=0
    )
    # 5 ms pulse on Env 1 torso is present at 5, 10, 15 ms and gone at 20 ms.
    assert snapshots[0]["history"][1, 0, 2, 2].item() == pytest.approx(2.0)
    assert snapshots[1]["history"][1, 1, 2, 2].item() == pytest.approx(2.0)
    assert snapshots[2]["history"][1, 2, 2, 2].item() == pytest.approx(2.0)
    assert snapshots[3]["history"][1, :, 2, 2].abs().max().item() == 0.0

    # Env 3 foot strike (10 ms) -> sustained (15 ms) -> liftoff (20 ms).
    # Initial air=10 ms: at 5 ms air=15 ms; at 10 ms contact=5 ms & last_air=20 ms;
    # at 15 ms contact=10 ms; at 20 ms air=5 ms & last_contact=15 ms.
    torch.testing.assert_close(
        snapshots[0]["air"][3, 0], torch.tensor(0.015), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        snapshots[1]["contact"][3, 0], torch.tensor(0.005), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        snapshots[1]["last_air"][3, 0], torch.tensor(0.020), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        snapshots[2]["contact"][3, 0], torch.tensor(0.010), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        snapshots[3]["air"][3, 0], torch.tensor(0.005), atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        snapshots[3]["last_contact"][3, 0], torch.tensor(0.015), atol=1e-6, rtol=0
    )

    # 20 ms boundary termination and timeout checks.
    state = RoughVelocityState(
        base_lin_vel_b=torch.zeros(num_envs, 3),
        base_ang_vel_b=torch.zeros(num_envs, 3),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(num_envs, 1),
        base_lin_vel_yaw=torch.zeros(num_envs, 3),
        base_ang_vel_w=torch.zeros(num_envs, 3),
        command=torch.tensor([[0.5, 0.0, 0.0]]).repeat(num_envs, 1),
        joint_pos=torch.tensor(config.default_joint_position).repeat(num_envs, 1),
        joint_vel=torch.zeros(num_envs, config.action_dim),
        joint_acc=torch.zeros(num_envs, config.action_dim),
        applied_torque=torch.zeros(num_envs, config.action_dim),
        action=torch.zeros(num_envs, config.action_dim),
        previous_action=torch.zeros(num_envs, config.action_dim),
        foot_vel_w=torch.ones(num_envs, 2, 3),
        foot_force_history=env._normal_history[:, :, :2],
        current_air_time=env._air_time[:, :2],
        current_contact_time=env._contact_time[:, :2],
        last_air_time=env._last_air_time[:, :2],
        illegal_force_history=env._normal_history[:, :, 2:],
        height_scan=torch.zeros(num_envs, 187),
        episode_step=torch.tensor([10, 10, 10, 10, config.max_episode_steps]),
        root_height=torch.full((num_envs,), 0.78),
    )
    terminated, truncated = compute_termination(config, state)
    assert terminated.tolist() == [False, False, True, False, False]
    assert truncated.tolist() == [False, False, False, False, True]
    rewards = compute_rewards(config, state, terminated)
    # Env 3 had 10 N left-foot force at 10 & 15 ms -> still inside 3-frame history for feet_slide.
    assert rewards.raw_terms["feet_slide"][3].item() == pytest.approx(2.0**0.5)
    assert rewards.raw_terms["feet_slide"][0].item() == 0.0


@pytest.mark.no_sim
@pytest.mark.parametrize(
    ("explicit_pd", "graph_motor", "override", "expected_calls"),
    [
        (False, False, None, [call(0.005)] * 4),
        (False, False, False, [call()]),
        (True, False, None, [call()]),
        (True, True, None, [call()]),
        (True, True, True, [call(0.005)] * 4),
    ],
)
def test_contact_sampling_schedule_and_override(
    explicit_pd: bool,
    graph_motor: bool,
    override: bool | None,
    expected_calls: list,
) -> None:
    """Implicit-drive tasks default to 5 ms; explicit PD/graph-motor default to 20 ms."""
    env = object.__new__(RoughVelocityEnv)
    env.sim_cfg = SimpleNamespace(physics_dt=0.005)
    env.cfg = SimpleNamespace(
        sim_steps_per_control=4, sample_contacts_per_physics_step=override
    )
    env.explicit_pd_effort_control = explicit_pd
    env._graph_motor = object() if graph_motor else None
    env.sensors = {}
    env.policy_joint_ids = torch.arange(2)
    env._position_target = torch.zeros(1, 2)
    env._kp = torch.ones(2)
    env._kd = torch.ones(2)
    env._effort_limit = torch.full((2,), 100.0)
    env._velocity_limit = torch.full((2,), 30.0)
    env._applied_effort = torch.zeros(1, 2)
    env._previous_physics_joint_velocity = torch.zeros(1, 2)
    env.robot = SimpleNamespace(
        body_data=SimpleNamespace(
            fetch_state=lambda: {"qpos": torch.zeros(1, 2), "qvel": torch.zeros(1, 2)}
        ),
        set_qf=lambda *a, **kw: None,
    )
    env.sim = SimpleNamespace(update=lambda *a, **kw: None)
    env._sample_reference_contacts = Mock()
    env._advance_physics()
    assert env._sample_reference_contacts.call_args_list == expected_calls


@pytest.mark.no_sim
@pytest.mark.gpu
def test_fused_contact_history_and_times_matches_pytorch_bit_exact() -> None:
    """CUDA fused contact history shift & timer update matches PyTorch bit-for-bit."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from embodichain.extensions.tasks.locomotion.velocity.rough._frame import (
        _update_reference_contact_history_and_times,
    )

    dev = torch.device("cuda")
    # 7 envs x 3 bodies covering: 0.0 N, 0.5 N (>0 N threshold), 1e-25 N (no sq underflow),
    # 1e30 N (no sq overflow), inf, NaN, and mixed transitions across 5 substeps.
    step_forces = [
        torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1e-25, 0.0, 0.0]],
                [[1e30, 0.0, 0.0], [float("inf"), 0.0, 0.0], [float("nan"), 1.0, 0.0]],
                [[0.0, 0.0, 2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
            device=dev,
        ),
        torch.tensor(
            [
                [[0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.25, 0.0, 0.0]],
                [[0.0, 0.0, 2.5], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
            device=dev,
        ),
        torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [[0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 10.0]],
            ],
            dtype=torch.float32,
            device=dev,
        ),
        torch.tensor(
            [
                [[0.0, 0.0, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
            device=dev,
        ),
    ]

    def make_state():
        return (
            torch.zeros((3, 3, 3), dtype=torch.float32, device=dev),
            torch.zeros((3, 3, 3, 3), dtype=torch.float32, device=dev),
            torch.zeros((3, 3), dtype=torch.float32, device=dev),
            torch.zeros((3, 3), dtype=torch.float32, device=dev),
            torch.zeros((3, 3), dtype=torch.float32, device=dev),
            torch.zeros((3, 3), dtype=torch.float32, device=dev),
        )

    ref_f, ref_h, ref_air, ref_cnt, ref_lair, ref_lcnt = make_state()
    wp_f, wp_h, wp_air, wp_cnt, wp_lair, wp_lcnt = make_state()
    cache: dict = {}

    with torch.inference_mode():
        for i, f in enumerate(step_forces):
            ref_f.copy_(f)
            wp_f.copy_(f)
            ref_h[:, 1:] = ref_h[:, :-1].clone()
            ref_h[:, 0].copy_(ref_f)
            update_contact_times(ref_f, 0.005, ref_air, ref_cnt, ref_lair, ref_lcnt)

            _update_reference_contact_history_and_times(
                wp_f, wp_h, 0.005, wp_air, wp_cnt, wp_lair, wp_lcnt, cache=cache
            )
            # 2nd hit records command; 3rd+ hits replay recorded command.
            if i == 0:
                assert cache["contact"][1] is None
            else:
                assert cache["contact"][1] is not None

            torch.testing.assert_close(wp_h, ref_h, atol=0.0, rtol=0.0, equal_nan=True)
            torch.testing.assert_close(wp_air, ref_air, atol=0.0, rtol=0.0)
            torch.testing.assert_close(wp_cnt, ref_cnt, atol=0.0, rtol=0.0)
            torch.testing.assert_close(wp_lair, ref_lair, atol=0.0, rtol=0.0)
            torch.testing.assert_close(wp_lcnt, ref_lcnt, atol=0.0, rtol=0.0)

        # Changing elapsed invalidates recorded command cleanly.
        prev_cmd = cache["contact"][1]
        _update_reference_contact_history_and_times(
            wp_f, wp_h, 0.02, wp_air, wp_cnt, wp_lair, wp_lcnt, cache=cache
        )
        assert cache["contact"][1] is None and prev_cmd is not None


@pytest.mark.no_sim
def test_push_interval_countdown_matches_naive_and_invalidates_on_external_write():
    def make_env():
        env = object.__new__(RoughVelocityEnv)
        env.cfg = SimpleNamespace(randomization=True, sim_steps_per_control=4)
        env.sim_cfg = SimpleNamespace(physics_dt=0.005)
        env.sim = SimpleNamespace(device=torch.device("cpu"))
        env._locomotion_generator = torch.Generator(device="cpu").manual_seed(123)
        env._push_remaining = torch.tensor(
            [0.10, 0.25, 0.50, 1.00], dtype=torch.float32
        )
        env._push_steps_until_check = 0
        env._push_remaining_tracked = None
        env._push_remaining_version = None
        env._state_cache = None
        env._reference_scan_reuse = None
        env._observation_cache = None
        root_vel = torch.zeros((4, 6), dtype=torch.float32)
        pushes: list[tuple[int, list[int], torch.Tensor]] = []
        step_idx = [0]

        def set_state(**kwargs):
            pushes.append(
                (
                    step_idx[0],
                    kwargs["env_ids"].tolist(),
                    kwargs["root_velocity"].clone(),
                )
            )

        env.robot = SimpleNamespace(
            body_data=SimpleNamespace(root_vel=root_vel), set_state=set_state
        )
        return env, pushes, step_idx

    env_fast, pushes_fast, step_fast = make_env()
    env_ref, pushes_ref, step_ref = make_env()

    for step in range(80):
        step_fast[0] = step
        step_ref[0] = step
        # Reference disables countdown every step so naive nonzero runs every step.
        env_ref._push_steps_until_check = 0
        env_ref._push_remaining_tracked = None
        env_fast._apply_reference_interval_events()
        env_ref._apply_reference_interval_events()

    assert len(pushes_fast) == len(pushes_ref) and len(pushes_fast) == 4
    for (s1, ids1, v1), (s2, ids2, v2) in zip(pushes_fast, pushes_ref):
        assert s1 == s2 and ids1 == ids2
        torch.testing.assert_close(v1, v2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        env_fast._push_remaining, env_ref._push_remaining, atol=0.0, rtol=0.0
    )

    # External direct mutation of _push_remaining must invalidate cached bound immediately.
    assert env_fast._push_steps_until_check > 10
    env_fast._push_remaining[2] = 0.01
    step_fast[0] = 80
    env_fast._apply_reference_interval_events()
    assert pushes_fast[-1][0] == 80 and pushes_fast[-1][1] == [2]
