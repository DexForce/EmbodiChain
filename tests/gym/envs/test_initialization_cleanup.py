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

"""Failed environment initialization releases only its own simulation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock
import random

import numpy as np
import pytest
import torch

import embodichain.lab.gym.envs.base_env as module

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("from_registration", [False, True])
def test_scene_preparation_owns_config_and_precedes_world(
    monkeypatch, from_registration
):
    from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
    from embodichain.lab.gym.envs.managers.cfg import FunctorCfg

    cfg = EmbodiedEnvCfg(extensions={"value": 1})
    prepared = []

    def prepare(owned, value):
        assert owned is not cfg
        owned.extensions["value"] = value.pop()
        prepared.append(owned)
        return owned

    def construct(env, owned, **kwargs):
        assert prepared == [owned]
        assert owned.extensions["value"] == 2
        raise RuntimeError("World boundary reached")

    declaration = {"func": prepare, "params": {"value": [2]}}
    kwargs = {"scene_preparation": declaration} if from_registration else {}
    if not from_registration:
        cfg.scene_preparation = FunctorCfg(**declaration)
    monkeypatch.setattr(module.BaseEnv, "__init__", construct)
    with pytest.raises(RuntimeError, match="World boundary reached"):
        EmbodiedEnv(cfg, **kwargs)
    assert cfg.extensions == {"value": 1}
    assert declaration["params"]["value"] == [2]


def test_invalid_preparation_result_never_constructs_world(monkeypatch):
    from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
    from embodichain.lab.gym.envs.managers.cfg import FunctorCfg

    construct = Mock()
    monkeypatch.setattr(module.BaseEnv, "__init__", construct)
    cfg = EmbodiedEnvCfg(scene_preparation=FunctorCfg(func=lambda cfg: {}))
    with pytest.raises(TypeError, match="must return EmbodiedEnvCfg"):
        EmbodiedEnv(cfg)
    construct.assert_not_called()


@pytest.mark.parametrize("seed", [None, 0, 42, -1])
def test_preparation_seed_precedes_hook_and_is_reused_during_scene_setup(
    monkeypatch, seed
):
    from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
    from embodichain.lab.gym.envs.managers.cfg import FunctorCfg

    seeds = []

    def seed_process(value):
        seeds.append(value)
        effective = 321 if value == -1 else value
        random.seed(effective)
        np.random.seed(effective)
        torch.manual_seed(effective)
        return effective

    monkeypatch.setattr(module, "set_seed", seed_process)
    prepared, scenes = [], []

    def sample():
        return (random.random(), float(np.random.random()), float(torch.rand(())))

    def prepare(owned):
        prepared.append((owned.seed, sample()))
        return owned

    def resolve_prepare(name):
        assert name == "seed_fixture:prepare"
        sample()  # Callable resolution/imports may consume process randomness.
        return prepare

    monkeypatch.setattr(
        "embodichain.lab.gym.envs.embodied_env.string_to_callable", resolve_prepare
    )

    def setup_scene(env, **kwargs):
        scenes.append((env.cfg.seed, sample(), env.np_random_seed))
        raise RuntimeError("World boundary reached")

    monkeypatch.setattr(module.BaseEnv, "_setup_scene", setup_scene)
    cfg = EmbodiedEnvCfg(
        seed=seed, scene_preparation=FunctorCfg(func="seed_fixture:prepare")
    )
    for initial in (12, 87):
        random.seed(initial)
        np.random.seed(initial)
        torch.manual_seed(initial)
        with pytest.raises(RuntimeError, match="World boundary reached"):
            EmbodiedEnv(cfg)
    assert cfg.seed == seed
    if seed is None:
        assert seeds == []
        assert prepared[0][1] != prepared[1][1]
    else:
        effective = 321 if seed == -1 else seed
        assert seeds == [seed, seed]
        assert prepared[0] == prepared[1]
        assert scenes[0] == scenes[1]
        assert prepared[0][0] == scenes[0][0] == scenes[0][2] == effective
        py = random.Random(effective)
        numpy = np.random.RandomState(effective)
        generator = torch.Generator().manual_seed(effective)
        expected = [
            (
                py.random(),
                float(numpy.random()),
                float(torch.rand((), generator=generator)),
            )
            for _ in range(2)
        ]
        assert prepared[0][1] == expected[0]
        assert scenes[0][1] == expected[1]


@pytest.mark.parametrize("phase", ["scene", "prepare", "robot"])
def test_initialization_failure_destroys_owned_simulation(monkeypatch, phase):
    error = ValueError("invalid scene declaration")
    sim = SimpleNamespace(profiler=Mock(), prepare=Mock(), destroy=Mock())
    flush = Mock()
    monkeypatch.setattr(module.SimulationManager, "flush_cleanup_queue", flush)

    def setup_scene(env, **kwargs):
        env.sim = sim
        if phase == "scene":
            raise error

    monkeypatch.setattr(module.BaseEnv, "_setup_scene", setup_scene)
    if phase == "prepare":
        sim.prepare.side_effect = error
    monkeypatch.setattr(module.BaseEnv, "_setup_robot", Mock(side_effect=error))
    with pytest.raises(ValueError) as caught:
        module.BaseEnv(module.EnvCfg())
    assert caught.value is error
    sim.destroy.assert_called_once_with(exit_process=False)
    flush.assert_not_called()


def test_initialization_failure_before_simulation_creation_preserves_error(monkeypatch):
    error = ValueError("invalid scene declaration")
    monkeypatch.setattr(module.BaseEnv, "_setup_scene", Mock(side_effect=error))
    with pytest.raises(ValueError) as caught:
        module.BaseEnv(module.EnvCfg())
    assert caught.value is error


def test_cleanup_failure_does_not_mask_initialization_error(monkeypatch):
    original = ValueError("invalid scene")
    sim = SimpleNamespace(destroy=Mock())

    def setup(env, **kwargs):
        env.sim = sim
        raise original

    monkeypatch.setattr(module.BaseEnv, "_setup_scene", setup)
    flush = Mock()
    monkeypatch.setattr(module.SimulationManager, "flush_cleanup_queue", flush)
    sim.destroy.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(ValueError) as caught:
        module.BaseEnv(module.EnvCfg())
    assert caught.value is original


def test_post_base_initialization_failure_releases_simulation(monkeypatch):
    import embodichain.lab.gym.envs.embodied_env as embodied_module

    sim = SimpleNamespace(destroy=Mock())

    def base_init(env, cfg, **kwargs):
        env.cfg = cfg
        env.sim = sim
        env._num_envs = 1
        env.robot = SimpleNamespace(joint_names=["joint"])
        env.active_joint_ids = [0]

    monkeypatch.setattr(module.BaseEnv, "__init__", base_init)
    monkeypatch.setattr(module.SimulationManager, "flush_cleanup_queue", Mock())
    original = ValueError("dataset initialization failed")
    monkeypatch.setattr(embodied_module, "DatasetManager", Mock(side_effect=original))
    cfg = embodied_module.EmbodiedEnvCfg(
        dataset={"save": object()}, filter_dataset_saving=False
    )
    with pytest.raises(ValueError) as caught:
        embodied_module.EmbodiedEnv(cfg)
    assert caught.value is original
    sim.destroy.assert_called_once_with(exit_process=False)


@pytest.mark.parametrize("filter_dataset", [False, True])
def test_disabled_outcomes_preflight_respects_effective_dataset(
    monkeypatch, filter_dataset
):
    from embodichain.lab.gym.envs import embodied_env

    def base_init(env, cfg, **kwargs):
        env.cfg = cfg
        env.sim = SimpleNamespace(device=torch.device("cpu"), destroy=Mock())
        env._num_envs = 1
        env.robot = SimpleNamespace(joint_names=["joint"])
        env.active_joint_ids = [0]

    monkeypatch.setattr(module.BaseEnv, "__init__", base_init)
    monkeypatch.setattr(
        embodied_env.EmbodiedEnv, "_log_initialization_summary", lambda self: None
    )
    recorder = Mock(side_effect=AssertionError("dataset recorder constructed"))
    monkeypatch.setattr(embodied_env, "DatasetManager", recorder)
    cfg = embodied_env.EmbodiedEnvCfg(
        dataset={"save": object()},
        filter_dataset_saving=filter_dataset,
        record_episode_outcomes=False,
    )
    if filter_dataset:
        env = embodied_env.EmbodiedEnv(cfg)
        assert env.rollout_buffer is None
    else:
        with pytest.raises(ValueError, match="record_episode_outcomes=False"):
            embodied_env.EmbodiedEnv(cfg)
    recorder.assert_not_called()


def test_simulation_instance_allocation_preserves_live_entries(monkeypatch):
    live = object()
    monkeypatch.setattr(module.SimulationManager, "_instances", {1: live})
    created = module.SimulationManager.__new__(module.SimulationManager)
    assert module.SimulationManager._instances[1] is live
    assert module.SimulationManager._instances[created.instance_id] is created
    assert created.instance_id != 1


def test_native_teardown_waits_until_failed_constructor_unwinds(monkeypatch):
    import gc
    import queue

    events = []
    pending = queue.Queue()
    monkeypatch.setattr(module.SimulationManager, "_cleanup_queue", pending)
    monkeypatch.setattr(module.SimulationManager, "_instances", {})
    monkeypatch.setattr(module.SimulationManager, "wait_scene_destruction", Mock())

    class NativeView:
        def __del__(self):
            events.append("release_view")

    def destroy(*, exit_process):
        assert exit_process is False
        events.append("queue_destroy")
        pending.put(lambda: events.append("destroy_world"))

    def setup(env, **kwargs):
        env.sim = SimpleNamespace(destroy=destroy)
        view = NativeView()
        raise ValueError("camera attachment failed")

    monkeypatch.setattr(module.BaseEnv, "_setup_scene", setup)
    try:
        module.BaseEnv(module.EnvCfg())
    except ValueError:
        assert events == ["queue_destroy"]
    else:
        pytest.fail("Expected failed initialization")
    gc.collect()
    module.SimulationManager.flush_cleanup_queue()
    assert events == ["queue_destroy", "release_view", "destroy_world"]
