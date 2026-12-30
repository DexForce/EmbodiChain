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

"""Provider-free behavior tests for :class:`ReplayWrapper`."""

from __future__ import annotations

from types import SimpleNamespace
from contextlib import contextmanager

import gymnasium as gym
import pytest
import torch
from tensordict import TensorDict

import embodichain.lab.gym.envs.wrapper.replay as replay_module
from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.lab.gym.envs.wrapper import ReplayWrapper


class _FakeSim:
    def __init__(self) -> None:
        self.physics_enabled: list[bool] = []
        self.updates: list[tuple[float, int]] = []
        self.rendered = 0

    def enable_physics(self, enabled: bool) -> None:
        self.physics_enabled.append(enabled)

    def update(self, physics_dt: float, substeps: int) -> None:
        self.updates.append((physics_dt, substeps))

    @contextmanager
    def render_frame(self, *, force_visualization: bool = False):
        self.rendered += 1
        yield


class _FakeFluidReader:
    def __init__(self) -> None:
        self.applied: list[list[int]] = []
        self.closed = False

    def apply(self, env, steps: torch.Tensor) -> None:
        self.applied.append(steps.tolist())

    def close(self) -> None:
        self.closed = True


class _FakeEnv(gym.Env):
    metadata = {}

    def __init__(self, num_envs: int = 1) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.max_episode_steps = 10
        self.step_dt = 0.04
        self.robot = SimpleNamespace(dof=2, joint_names=["joint0", "joint1"])
        self.active_joint_ids = [0, 1]
        self.sim = _FakeSim()
        self.sim_cfg = SimpleNamespace(physics_dt=0.01)
        self.cfg = SimpleNamespace(sim_steps_per_control=4)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(num_envs, 2))
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(num_envs, 1))
        self.received_actions: list[object] = []
        self.last_restored = None
        self.closed = False
        self._replay_no_auto_reset = False

    def reset(self, *, seed=None, options=None):
        del seed, options
        return self.get_obs(), {}

    def step(self, action):
        self.received_actions.append(action)
        return (
            self.get_obs(),
            torch.ones(self.num_envs),
            torch.zeros(self.num_envs, dtype=torch.bool),
            torch.zeros(self.num_envs, dtype=torch.bool),
            {},
        )

    def get_obs(self):
        return {"obs": torch.zeros(self.num_envs, 1)}

    def close(self):
        self.closed = True


def _trajectory(
    *,
    num_envs: int = 1,
    num_steps: int = 2,
    action_width: int = 2,
    meta_updates: dict[str, object] | None = None,
) -> dict:
    qpos = torch.arange(num_envs * num_steps * 2, dtype=torch.float32).reshape(
        num_envs, num_steps, 2
    )
    states = TensorDict(
        {
            "robot": TensorDict(
                {
                    "root_pose": torch.zeros(num_envs, num_steps, 7),
                    "qpos": qpos,
                },
                batch_size=[num_envs, num_steps],
            )
        },
        batch_size=[num_envs, num_steps],
    )
    meta: dict[str, object] = {
        "num_envs": num_envs,
        "num_steps": num_steps,
        "lengths": [num_steps] * num_envs,
        "robot_dof": 2,
        "active_joint_ids": [0, 1],
        "expert_trajectory_schema_version": 1,
        "joint_command_mode": "position",
        "joint_names": ["joint0", "joint1"],
        "qpos_slice": [0, 2],
        "qvel_slice": None,
        "step_dt": 0.04,
    }
    if meta_updates:
        meta.update(meta_updates)
    return {
        "states": states,
        "actions": torch.arange(
            num_envs * num_steps * action_width, dtype=torch.float32
        ).reshape(num_envs, num_steps, action_width),
        "meta": meta,
    }


@pytest.fixture
def fake_restore(monkeypatch):
    def restore(env, state):
        env.last_restored = state.clone()

    monkeypatch.setattr(replay_module, "restore_trajectory_state", restore)


@pytest.mark.parametrize("mode", ["kinematic", "control"])
def test_state_replay_modes_restore_states_and_truncate(fake_restore, mode):
    env = _FakeEnv()
    wrapper = ReplayWrapper(env, _trajectory(), mode=mode)

    wrapper.reset()
    assert env.sim.physics_enabled == [False]
    _, reward, terminated, truncated, info = wrapper.step(None)
    assert torch.equal(env.last_restored["robot"]["qpos"], torch.tensor([[0.0, 1.0]]))
    assert torch.equal(reward, torch.zeros(1))
    assert not bool(terminated.item())
    assert not bool(truncated.item())
    assert info == {}

    _, _, _, truncated, _ = wrapper.step(None)
    assert bool(truncated.item())


def test_control_mode_clamps_scrub_to_last_recorded_state(fake_restore):
    env = _FakeEnv()
    wrapper = ReplayWrapper(env, _trajectory(), mode="control")

    wrapper.reset()
    wrapper.go_to_step(99)

    assert wrapper.control_max_step == 1
    assert torch.equal(env.last_restored["robot"]["qpos"], torch.tensor([[2.0, 3.0]]))
    assert wrapper._replay_steps.tolist() == [1]


@pytest.mark.parametrize("composition", [None, {"discount": 0.9}])
def test_dynamic_replay_preserves_randomized_camera_pose(fake_restore, composition):
    from unittest.mock import Mock
    from embodichain.lab.sim.sensors.camera import Camera

    env = _FakeEnv()
    pose = torch.zeros(1, 3)
    camera = Camera.__new__(Camera)
    camera.cfg = SimpleNamespace(ground_plane_visible=True, sample_phase=None)
    camera._device = env.device
    camera._sample_metadata = {"valid": torch.ones(1, dtype=torch.bool)}
    camera.set_ground_plane_visibility = lambda *args: None
    camera._reset_pose = lambda env_ids: pose.zero_()
    contact = SimpleNamespace(reset=Mock())
    env.sensors = {"camera": camera, "contact": contact}
    env.cfg.rl_task = SimpleNamespace(reward_composition=composition)
    env.reward_manager = SimpleNamespace(
        reset=lambda **kwargs: None, initialize_observation=lambda *args: None
    )
    env.observation_manager = SimpleNamespace(
        has_history=False, reset=lambda **kwargs: None
    )
    env._capture_observation = lambda: SimpleNamespace(
        policy={"obs": pose[:, :1].clone()}
    )

    def randomized_reset(**kwargs):
        pose[:, 0] = 0.25
        camera._sample_metadata["valid"].fill_(True)
        return env.get_obs(), {}

    env.reset = randomized_reset
    wrapper = ReplayWrapper(env, _trajectory(), mode="dynamic")
    wrapper.reset()
    torch.testing.assert_close(pose[:, 0], torch.tensor([0.25]))
    assert contact.reset.call_count == int(composition is not None)
    assert camera._sample_metadata["valid"].tolist() == [composition is None]


@pytest.mark.parametrize("sample_phase", ["render", "physics"])
def test_dynamic_replay_resamples_scheduled_stereo_before_seeding_rewards(
    monkeypatch, sample_phase
):
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.sensors import (
        BaseSensor,
        SensorCfg,
        SensorContext,
        SensorRegistration,
        StereoCamera,
        StereoCameraCfg,
        register_sensor,
    )
    from embodichain.lab.sim.sensors import registry
    from embodichain.utils import configclass

    env = _FakeEnv()
    scene = SimpleNamespace(disparity=2.0, published_disparity=2.0, boundary=0)
    context = SensorContext(
        device=env.device,
        num_instances=1,
        clock=SimpleNamespace(),
        state=SimpleNamespace(),
    )

    @configclass
    class SyntheticStereoCfg(StereoCameraCfg):
        sensor_type: str = "ReplaySyntheticStereo"

    class SyntheticStereo(StereoCamera):
        def __init__(self, cfg, *, context):
            self.randomized_pose = torch.zeros(1, 3)
            BaseSensor.__init__(self, cfg, context=context)

        def _build_sensor_from_config(self, cfg, device):
            self._data_buffer = TensorDict(
                {"disparity": torch.zeros(1, 1, 1, 1)}, batch_size=[1]
            )

        def update(self, **kwargs):
            assert kwargs["fetch_only"] == (sample_phase == "render")
            self._data_buffer["disparity"].fill_(scene.published_disparity)

        def set_ground_plane_visibility(self, *args):
            pass

        def _reset_pose(self, env_ids):
            self.randomized_pose.zero_()

    monkeypatch.setattr(registry, "_registrations", registry._registrations.copy())
    register_sensor(
        SensorRegistration("ReplaySyntheticStereo", SyntheticStereoCfg, SyntheticStereo)
    )
    cfg = SensorCfg.from_dict(
        {
            "sensor_type": "ReplaySyntheticStereo",
            "uid": "stereo",
            "sample_phase": sample_phase,
            "sample_period": 0.1,
            "enable_disparity": True,
        }
    )
    camera = registry.get_sensor_registration(cfg.sensor_type).factory(
        cfg, context=context
    )
    env.sensors = {"stereo": camera}
    env.sim._sampling_sensors = {sample_phase: {"stereo": camera}}
    env.sim.simulation_time = 0.01
    env.sim.physics_step_index = 1
    seeds = []

    env.sim.sync_render_state = lambda: setattr(
        scene, "published_disparity", scene.disparity
    )

    def capture():
        env.sim.sync_render_state()
        scene.boundary += 1
        SimulationManager._sample_managed_sensors(
            env.sim, "render", scene.boundary, 0.01, rendered_camera_uids={camera.uid}
        )
        return SimpleNamespace(
            policy={"obs": camera.get_data()["disparity"].flatten(1).clone()}
        )

    def seed(frame, ids):
        seeds.append(
            (frame.policy["obs"].item(), camera.get_sample_metadata()["valid"].item())
        )

    def reset(**kwargs):
        camera.reset()
        camera.randomized_pose[:, 0] = 0.25
        # A reset stabilization step acquires physics-sampled plugins first.
        SimulationManager._sample_managed_sensors(env.sim, "physics", 1, 0.01)
        frame = capture()
        seed(frame, [0])
        return frame.policy, {}

    env.reset = reset
    env._capture_observation = capture
    env.get_obs = lambda: capture().policy
    env.cfg.rl_task = SimpleNamespace(reward_composition={"discount": 0.9})
    env.observation_manager = SimpleNamespace(
        has_history=False, reset=lambda **kw: None
    )
    env.reward_manager = SimpleNamespace(
        reset=lambda **kw: None, initialize_observation=seed
    )
    monkeypatch.setattr(
        replay_module,
        "restore_trajectory_state",
        lambda *args: setattr(scene, "disparity", 8.0),
    )
    wrapper = ReplayWrapper(env, _trajectory(), mode="dynamic")
    observation, _ = wrapper.reset()
    torch.testing.assert_close(observation["obs"], torch.tensor([[8.0]]))
    assert seeds == [(2.0, True), (8.0, True)]
    torch.testing.assert_close(camera.randomized_pose[:, 0], torch.tensor([0.25]))
    sample_id = camera.get_sample_metadata()["sample_id"].clone()
    SimulationManager._sample_managed_sensors(env.sim, "physics", 1, 0.01)
    capture()
    torch.testing.assert_close(camera.get_sample_metadata()["sample_id"], sample_id)
    assert env.sim.updates == []


def test_dynamic_replay_acquires_restored_state_without_fabricating_step_samples(
    monkeypatch,
):
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.sensors import (
        FrameTransform,
        FrameTransformCfg,
        JointEncoder,
        JointEncoderCfg,
        RayDepthCamera,
        RayDepthCameraCfg,
        SensorContext,
    )

    env = _FakeEnv()
    qpos, qvel = torch.tensor([[2.0, 3.0]]), torch.tensor([[0.1, 0.2]])
    pose = torch.tensor([[2.0, 0, 0, 0, 0, 0, 1]])
    plane_height = torch.tensor([2.0])

    class PlaneRays:
        def cast(self, origins, directions, max_distance):
            distance = (plane_height[:, None] - origins[..., 2]) / directions[..., 2]
            return distance, torch.zeros_like(distance, dtype=torch.int32)

    context = SensorContext(
        device=env.device,
        num_instances=1,
        clock=SimpleNamespace(),
        state=SimpleNamespace(
            get_joint_names=lambda uid: ("joint0", "joint1"),
            get_joint_state=lambda uid: {"qpos": qpos, "qvel": qvel},
            get_frame_state=lambda *args: {"pose": pose},
        ),
        ray_factory=lambda *args: PlaneRays(),
    )

    class StepBoundEncoder(JointEncoder):
        @property
        def supports_restored_state_sampling(self):
            return False

        def update(self, **kwargs):
            if kwargs["sample_dt"] <= 0:
                raise ValueError("This sensor requires a completed physics step.")
            super().update(**kwargs)

    encoder = JointEncoder(
        JointEncoderCfg(uid="encoder", asset_uid="robot", sample_period=1.0),
        context=context,
    )
    frame_sensor = FrameTransform(
        FrameTransformCfg(uid="frame", target_uid="robot", sample_period=1.0),
        context=context,
    )
    stepped = StepBoundEncoder(
        JointEncoderCfg(uid="stepped", asset_uid="robot", sample_period=1.0),
        context=context,
    )
    depth_camera = RayDepthCamera(
        RayDepthCameraCfg(uid="depth", width=1, height=1, sample_period=1.0),
        context=context,
    )
    env.sensors = {s.uid: s for s in (encoder, frame_sensor, stepped, depth_camera)}
    for sensor in env.sensors.values():
        sensor._bind(
            0,
            (lambda: torch.eye(4).unsqueeze(0)) if sensor is depth_camera else None,
        )
    env.sim._sampling_sensors = {"physics": env.sensors}
    env.sim.simulation_time, env.sim.physics_step_index = 0.01, 1
    seeds = []

    def capture():
        return SimpleNamespace(
            policy={
                "qpos": encoder.get_data()["qpos"].clone(),
                "qvel": encoder.get_data()["qvel"].clone(),
                "position": frame_sensor.get_data()["transform"][:, :3, 3].clone(),
                "depth": depth_camera.get_data()["depth"].clone(),
            }
        )

    def seed(frame, ids):
        seeds.append(frame.policy)

    def reset(**kwargs):
        for sensor in env.sensors.values():
            sensor.reset()
        SimulationManager._sample_managed_sensors(env.sim, "physics", 1, 0.01)
        frame = capture()
        seed(frame, [0])
        return frame.policy, {}

    def restore(*args):
        qpos.copy_(torch.tensor([[8.0, 9.0]]))
        qvel.copy_(torch.tensor([[0.5, 0.6]]))
        pose[:, 0] = 8.0
        plane_height.fill_(8.0)

    env.reset, env._capture_observation = reset, capture
    env.cfg.rl_task = SimpleNamespace(reward_composition={"discount": 0.9})
    env.reward_manager = SimpleNamespace(
        reset=lambda **kw: None, initialize_observation=seed
    )
    monkeypatch.setattr(replay_module, "restore_trajectory_state", restore)
    observation, _ = ReplayWrapper(env, _trajectory(), mode="dynamic").reset()
    torch.testing.assert_close(observation["depth"], torch.tensor([[[8.0]]]))
    torch.testing.assert_close(observation["qpos"], torch.tensor([[8.0, 9.0]]))
    torch.testing.assert_close(observation["qvel"], torch.tensor([[0.5, 0.6]]))
    torch.testing.assert_close(observation["position"], torch.tensor([[8.0, 0, 0]]))
    torch.testing.assert_close(seeds[0]["qpos"], torch.tensor([[2.0, 3.0]]))
    torch.testing.assert_close(seeds[1]["qpos"], observation["qpos"])
    torch.testing.assert_close(seeds[0]["depth"], torch.tensor([[[2.0]]]))
    torch.testing.assert_close(seeds[1]["depth"], observation["depth"])
    assert encoder.get_sample_metadata()["valid"].tolist() == [True]
    assert frame_sensor.get_sample_metadata()["valid"].tolist() == [True]
    assert depth_camera.get_sample_metadata()["valid"].tolist() == [True]
    assert stepped.get_sample_metadata()["valid"].tolist() == [False]
    assert env.sim.updates == []
    sample_id = encoder.get_sample_metadata()["sample_id"].clone()
    # Step-bound sensors acquire at the first real step, without waiting for
    # the period from the pre-restore sample. Snapshot cadence remains intact.
    env.sim.simulation_time, env.sim.physics_step_index = 0.02, 2
    SimulationManager._sample_managed_sensors(env.sim, "physics", 2, 0.01)
    assert stepped.get_sample_metadata()["valid"].tolist() == [True]
    torch.testing.assert_close(stepped.get_data()["qpos"], observation["qpos"])
    torch.testing.assert_close(encoder.get_sample_metadata()["sample_id"], sample_id)


def test_dynamic_replay_seeds_shaping_from_restored_goal_observation(monkeypatch):
    from embodichain.lab.gym.envs.managers.cfg import ObservationCfg
    from embodichain.lab.gym.envs.managers.skill_objective import (
        SkillObjectiveObservation,
    )
    from embodichain.lab.gym.envs.managers.reward_composition import (
        compose_reward_terms,
    )
    from embodichain.lab.gym.envs.managers.reward_context import RewardTransitionContext
    from embodichain.lab.gym.envs.managers.reward_manager import RewardManager

    env = _FakeEnv()
    env.positions = torch.zeros(1, 2)
    env.sim.physics_step_index = 0
    env.robot.get_joint_ids = lambda part: [0, 1]
    env.robot.get_qpos = lambda part: env.positions
    env.sim.get_robot = lambda uid: env.robot
    env.episode_context = SimpleNamespace(episode_ids=(0,))
    env.cfg.rl_task = SimpleNamespace(reward_composition={"discount": 0.9})
    cfg = ObservationCfg(
        name="goal",
        params={
            "objective": {
                "skill_id": "move_joints",
                "binding": {"robot": "robot", "motion_part": "arm"},
                "goal": {"positions": [0.0, 0.0]},
            }
        },
    )
    objective = SkillObjectiveObservation(cfg, env)
    env.observation_manager = SimpleNamespace(
        has_history=False,
        _mode_class_functor_cfgs={"add": [SimpleNamespace(func=objective)]},
        reset=lambda env_ids: objective.reset(env_ids),
    )
    env.reward_manager = RewardManager(
        compose_reward_terms(
            {
                "discount": 0.9,
                "skills": [
                    {
                        "skill_id": "move_joints",
                        "profile": "measured_potential",
                        "metrics": {"potential": {"field": "goal", "index": 0}},
                    }
                ],
            },
            program=False,
        ),
        env,
    )
    revision = 0

    def capture():
        nonlocal revision
        revision += 1
        sample = objective(env, {})
        return SimpleNamespace(
            policy={"obs": sample.values[:, :1]},
            fields={"goal": sample},
            episode_ids=(0,),
            episode_owner=env.episode_context,
            revision=revision,
        )

    def reset(**kwargs):
        env.positions.zero_()
        env.positions[:, 0] = 0.1 * torch.atanh(torch.tensor(0.8))
        env.observation_manager.reset([0])
        env.reward_manager.reset([0])
        frame = capture()
        env.reward_manager.initialize_observation(frame, [0])
        return frame.policy, {}

    def step(action):
        env.sim.physics_step_index += 1
        frame = capture()
        objective.advance_observation()
        env.reward_manager.transition_context = RewardTransitionContext(
            frame, torch.zeros(1, dtype=torch.bool)
        )
        value, _ = env.reward_manager.compute(frame.policy, action, {})
        return (
            frame.policy,
            value,
            torch.zeros(1, dtype=torch.bool),
            torch.zeros(1, dtype=torch.bool),
            {},
        )

    env.reset, env.step, env._capture_observation = reset, step, capture
    env.get_obs = lambda: capture().policy
    trajectory = _trajectory()
    trajectory["states"]["robot"]["qpos"].zero_()
    trajectory["states"]["robot"]["qpos"][:, :, 0] = 0.1 * torch.atanh(
        torch.tensor(0.2)
    )
    monkeypatch.setattr(
        replay_module,
        "restore_trajectory_state",
        lambda host, state: setattr(host, "positions", state["robot"]["qpos"].clone()),
    )
    wrapper = ReplayWrapper(env, trajectory, mode="dynamic")
    wrapper.reset()
    _, value, _, _, _ = wrapper.step(None)
    # Holding phi=.8 after restoration earns .9*.8-.8, with no reset-to-restore bonus.
    torch.testing.assert_close(value, torch.tensor([-0.08]), atol=1e-6, rtol=0)


def test_broadcast_replay_preserves_per_env_lengths():
    trajectory = _trajectory(
        num_envs=1,
        meta_updates={"lengths": torch.tensor([2])},
    )
    wrapper = ReplayWrapper(_FakeEnv(num_envs=2), trajectory, mode="kinematic")

    assert wrapper._lengths.tolist() == [2, 2]


@pytest.mark.parametrize(
    ("seal", "status", "accepted"),
    [
        (None, "not_recorded", None),
        ({"accepted": True, "observation_revision": 17}, "not_recorded", None),
        ({"accepted": False, "observation_revision": None}, "not_run", False),
    ],
)
def test_trajectory_replays_without_sealed_observations(
    fake_restore, seal, status, accepted
):
    from embodichain.lab.evaluation import (
        EvaluationSpec,
        PredicateSpec,
        builtin_predicates,
    )

    env = _FakeEnv(num_envs=2)
    env._final_acceptance_rules = (
        (
            "near",
            builtin_predicates().compile(
                EvaluationSpec(
                    {
                        "near": PredicateSpec(
                            "near_target",
                            {
                                "position": "rigid_objects/a/pose",
                                "target": "rigid_objects/b/pose",
                            },
                            {"tolerance": 0.5},
                        )
                    },
                    ("near",),
                )
            ),
        ),
    )
    trajectory = _trajectory()
    if seal is not None:
        trajectory["meta"]["demo_episodes"] = [{"final_acceptance": seal}]
    wrapper = ReplayWrapper(env, trajectory, mode="kinematic")
    assert (
        wrapper.final_acceptance
        == (
            {
                "status": status,
                "accepted": accepted,
                "recorded_accepted": seal["accepted"] if seal is not None else None,
            },
        )
        * 2
    )
    wrapper.reset()
    _, _, _, truncated, info = wrapper.step(None)
    assert not truncated.any()
    assert info == {}
    assert trajectory["meta"]["num_envs"] == 1


@pytest.mark.parametrize("enabled", [True, False])
def test_failed_dynamic_restore_preserves_physics(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    env = _FakeEnv()
    env.sim = SimpleNamespace(physics_enabled=enabled)
    env.sim.enable_physics = lambda value: setattr(env.sim, "physics_enabled", value)

    def fail(*args: object) -> None:
        assert not env.sim.physics_enabled
        raise RuntimeError("restore failed")

    monkeypatch.setattr(replay_module, "restore_trajectory_state", fail)
    replay = ReplayWrapper(env, _trajectory(), mode="dynamic")
    with pytest.raises(RuntimeError, match="restore failed"):
        replay.reset()
    assert env.sim.physics_enabled is enabled


def test_dynamic_replay_decodes_position_velocity_expert_action(fake_restore):
    env = _FakeEnv()
    trajectory = _trajectory(
        action_width=4,
        meta_updates={
            "action_kind": "expert",
            "joint_command_mode": "position_velocity",
            "qpos_slice": [0, 2],
            "qvel_slice": [2, 4],
        },
    )
    wrapper = ReplayWrapper(env, trajectory, mode="dynamic")

    wrapper.reset()
    wrapper.step(None)

    assert env.sim.physics_enabled == [False, True]
    assert env._replay_no_auto_reset is True
    action = env.received_actions[0]
    assert isinstance(action, ControllerAction)
    assert torch.equal(action.value["qpos"], torch.tensor([[0.0, 1.0]]))
    assert torch.equal(action.value["qvel"], torch.tensor([[2.0, 3.0]]))


def test_replay_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Invalid replay mode"):
        ReplayWrapper(_FakeEnv(), _trajectory(), mode="unsupported")


def _cable_replay_case():
    env = _FakeEnv()
    trajectory = _trajectory()
    cable_state = torch.zeros(1, 3, 13)
    cable_state[..., 6] = 1
    trajectory["states"]["cables"] = TensorDict(
        {
            "wire": {
                "segment_state_w": cable_state[:, None].expand(-1, 2, -1, -1).clone()
            }
        },
        batch_size=[1, 2],
    )
    env.sim._cable_objects = {
        "wire": SimpleNamespace(data=SimpleNamespace(segment_state_w=cable_state))
    }
    env.sim._articulations = {}
    env.sim._rigid_objects = {}
    env.robot.get_qpos = lambda: torch.tensor([[0.0, 1.0]])
    env.robot.get_local_pose = lambda: torch.zeros(1, 7)
    return env, trajectory


def test_cable_dynamic_replay_uses_reset_without_restoring_observations(fake_restore):
    env, trajectory = _cable_replay_case()
    wrapper = ReplayWrapper(env, trajectory, mode="dynamic")
    wrapper.reset()
    assert env.last_restored is None
    assert env.sim.physics_enabled == [True]
    wrapper.step(None)
    torch.testing.assert_close(env.received_actions[0], trajectory["actions"][:, 0])
    with pytest.raises(NotImplementedError, match="scrubbing"):
        wrapper.go_to_step(1)
    with pytest.raises(ValueError, match="reset_ids"):
        wrapper.reset(options={"reset_ids": [0]})


def test_cable_dynamic_replay_rejects_a_mid_episode_initial_observation(fake_restore):
    env, trajectory = _cable_replay_case()
    trajectory["states"]["cables", "wire", "segment_state_w"][0, 0, 0, 0] = 0.1
    wrapper = ReplayWrapper(env, trajectory, mode="dynamic")
    with pytest.raises(ValueError, match="differs from the full reset"):
        wrapper.reset()
    assert env.last_restored is None and not env.received_actions


@pytest.mark.parametrize("mode", ["kinematic", "control"])
def test_cable_replay_rejects_history_free_state_modes_before_mutation(mode):
    env, trajectory = _cable_replay_case()
    with pytest.raises(NotImplementedError, match="dynamic"):
        ReplayWrapper(env, trajectory, mode=mode)
    assert env.sim.physics_enabled == []


def test_cable_replay_rejects_broadcast_world_states():
    env, trajectory = _cable_replay_case()
    with pytest.raises(ValueError, match="environment counts"):
        ReplayWrapper(_FakeEnv(num_envs=2), trajectory, mode="dynamic")


def test_cable_scene_replay_rejects_recording_without_cable_initial_observations():
    env, trajectory = _cable_replay_case()
    del trajectory["states"]["cables"]
    with pytest.raises(ValueError, match="every scene cable"):
        ReplayWrapper(env, trajectory, mode="dynamic")
    assert env.sim.physics_enabled == []


def test_cable_replay_preserves_task_context_and_initial_observation_history(
    fake_restore,
):
    from unittest.mock import Mock

    env, trajectory = _cable_replay_case()
    initial = {"schema_version": 1, "targets": {"goal": [0.0, 0.0, 1.0]}}
    trajectory["meta"]["demo_episodes"] = [{"task_initial_state": initial}]
    env.termination_manager = object()
    env.restore_task_initial_state = Mock()
    env.get_info = lambda: {"task_context": "restored"}
    env.observation_manager = SimpleNamespace(has_history=True)
    frame = SimpleNamespace(policy={"recorded_observation": torch.ones(1, 1)})
    env._capture_observation = lambda: frame
    env._record_initial_observation = Mock()
    env._seed_recording_state = Mock()

    wrapper = ReplayWrapper(env, trajectory, mode="dynamic")
    obs, info = wrapper.reset()

    assert env.last_restored is None
    env.restore_task_initial_state.assert_called_once_with(initial)
    assert obs is frame.policy
    assert info == {"task_context": "restored"}
    assert env._record_initial_observation.call_args.args[0] is frame
    assert env._record_initial_observation.call_args.args[1].tolist() == [0]
    assert env._seed_recording_state.call_args.args[0] is frame.policy


@pytest.mark.parametrize("source_env_id", [0, 1])
@pytest.mark.parametrize("target_origin", [(0.0, 0.0, 0.0), (10.0, -2.0, 3.0)])
def test_auto_saved_cable_row_replays_at_target_arena_origin(
    tmp_path, source_env_id, target_origin
):
    from copy import deepcopy
    from types import MethodType

    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
    from embodichain.lab.gym.envs.episode_context import EpisodeContext
    from embodichain.lab.gym.utils.gym_utils import load_trajectory

    target, _ = _cable_replay_case()
    local_state = target.sim._cable_objects["wire"].data.segment_state_w.clone()
    local_state[0, :, 0] = torch.tensor([0.1, 0.2, 0.3])
    local_state[..., 7:] = 0.01
    target.sim.arena_offsets = torch.tensor([target_origin])
    target_state = local_state.clone()
    target_state[..., :3] += target.sim.arena_offsets[:, None, :]
    target.sim._cable_objects["wire"].data.segment_state_w = target_state

    source = _FakeEnv(num_envs=2)
    source.robot.uid = "robot"
    source.physics_dt = 0.01
    source.control_frequency = 25
    source.sim._articulations = {}
    source.sim._rigid_objects = {}
    source.sim.arena_offsets = torch.tensor([[0.0, 0.0, 0.0], [5.0, 2.0, 1.0]])
    trajectory = _trajectory(num_envs=2)
    trajectory["states"]["robot", "qpos"][:] = torch.tensor([0.0, 1.0])
    states = local_state[:, None].repeat(2, 2, 1, 1)
    states[..., :3] += source.sim.arena_offsets[:, None, None, :]
    trajectory["states"]["cables"] = TensorDict(
        {"wire": {"segment_state_w": states}}, batch_size=[2, 2]
    )
    source._traj_buffer = TensorDict(
        {"states": trajectory["states"], "actions": trajectory["actions"]},
        batch_size=[2, 2],
    )
    source._traj_steps = torch.tensor([2, 2])
    source.cfg.trajectory_auto_save = True
    source.cfg.trajectory_save_dir = str(tmp_path)
    source._traj_save_count = 0
    source._demo_episode_metadata = [
        {"env_id": row, "length": 2, "episode_uuid": f"episode-{row}"}
        for row in range(2)
    ]
    source.get_demo_episode_metadata = lambda row: deepcopy(
        source._demo_episode_metadata[row]
    )
    source._trajectory_action_metadata = lambda: {"action_kind": "policy"}
    source.episode_context = EpisodeContext(2)
    source.episode_context._begin_episode([0, 1])
    source.episode_context._finish_initialization([0, 1])
    source.save_trajectory = MethodType(EmbodiedEnv.save_trajectory, source)

    path = EmbodiedEnv._save_trajectory_for_env(source, source_env_id)
    saved = load_trajectory(path)
    assert saved["meta"]["num_envs"] == 1
    assert saved["meta"]["env_ids"] == [source_env_id]
    assert saved["meta"]["arena_origins_w"] == [
        source.sim.arena_offsets[source_env_id].tolist()
    ]
    recorded = saved["states"]["cables", "wire", "segment_state_w"].clone()
    wrapper = ReplayWrapper(target, saved)
    wrapper.reset()
    wrapper.step(None)
    torch.testing.assert_close(
        target.received_actions[0], trajectory["actions"][[source_env_id], 0]
    )
    torch.testing.assert_close(
        saved["states"]["cables", "wire", "segment_state_w"], recorded
    )
    torch.testing.assert_close(
        target.sim._cable_objects["wire"].data.segment_state_w, target_state
    )
    target_state[..., 0] += 0.1
    with pytest.raises(ValueError, match="differs from the full reset"):
        wrapper.reset()


@pytest.mark.parametrize("origins", [[[0.0, 0.0]], [[float("nan"), 0.0, 0.0]]])
def test_cable_replay_rejects_invalid_source_origins_before_reset(origins):
    env, trajectory = _cable_replay_case()
    trajectory["meta"]["arena_origins_w"] = origins
    with pytest.raises(ValueError, match="arena_origins_w"):
        ReplayWrapper(env, trajectory)
    assert env.sim.physics_enabled == []


@pytest.mark.parametrize("mode", ["kinematic", "control"])
def test_fluid_kinematic_and_control_restore_recorded_frames(fake_restore, mode):
    env = _FakeEnv()
    env.cfg.fluid_object = [object()]
    reader = _FakeFluidReader()
    replay = ReplayWrapper(env, _trajectory(), mode=mode, fluid_reader=reader)

    replay.reset()
    replay.step(None)
    if mode == "control":
        replay.go_to_step(1)

    assert reader.applied == ([[0], [0], [1]] if mode == "control" else [[0], [0]])
    assert env.sim.updates == []
    assert env.sim.rendered == (2 if mode == "control" else 1)
    replay.close()
    assert reader.closed


def test_fluid_dynamic_restores_only_initial_particles(fake_restore):
    env = _FakeEnv()
    env.cfg.fluid_object = [object()]
    reader = _FakeFluidReader()
    replay = ReplayWrapper(env, _trajectory(), mode="dynamic", fluid_reader=reader)

    replay.reset()
    replay.step(None)

    assert reader.applied == [[0]]
    assert len(env.received_actions) == 1
    replay.close()


@pytest.mark.parametrize("num_envs", [1, 2])
def test_fluid_control_can_seek_recorded_terminal_state(fake_restore, num_envs):
    env = _FakeEnv(num_envs=num_envs)
    env.cfg.fluid_object = [object()]
    reader = _FakeFluidReader()
    trajectory = _trajectory()
    trajectory["terminal_states"] = trajectory["states"][:, -1].clone()
    trajectory["terminal_states"]["robot"]["qpos"].fill_(10.0)
    replay = ReplayWrapper(env, trajectory, mode="control", fluid_reader=reader)

    replay.reset()
    replay.go_to_step(2)

    assert replay.control_max_step == 2
    assert reader.applied == [[0] * num_envs, [2] * num_envs]
    torch.testing.assert_close(
        env.last_restored["robot"]["qpos"], torch.full((num_envs, 2), 10.0)
    )
    replay.close()


@pytest.mark.parametrize(
    "lengths,expected_qpos",
    [([2], [[2.0, 3.0]]), ([1, 2], [[10.0, 10.0], [6.0, 7.0]])],
)
@pytest.mark.parametrize(
    "target_device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]
)
def test_fluid_control_horizon_keeps_rigid_and_particle_frames_aligned(
    fake_restore, lengths, expected_qpos, target_device
):
    env = _FakeEnv(num_envs=len(lengths))
    env.device = torch.device(target_device)
    env.max_episode_steps = 1
    env.cfg.fluid_object = [object()]
    reader = _FakeFluidReader()
    trajectory = _trajectory(num_envs=len(lengths), meta_updates={"lengths": lengths})
    trajectory["terminal_states"] = trajectory["states"][:, -1].clone()
    trajectory["terminal_states"]["robot"]["qpos"].fill_(10.0)
    replay = ReplayWrapper(env, trajectory, mode="control", fluid_reader=reader)

    replay.reset()
    replay.go_to_step(99)

    assert replay.control_max_step == 1
    assert reader.applied[-1] == [1] * len(lengths)
    torch.testing.assert_close(
        env.last_restored["robot"]["qpos"], torch.tensor(expected_qpos)
    )
    replay.close()


def test_fluid_artifact_rejects_scene_without_fluid():
    trajectory = _trajectory()
    trajectory["meta"]["fluid_state"] = {"schema_version": 1}
    with pytest.raises(ValueError, match="configured fluid"):
        ReplayWrapper(_FakeEnv(), trajectory, mode="kinematic")
