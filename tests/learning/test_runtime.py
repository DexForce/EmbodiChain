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

from types import SimpleNamespace
from contextlib import ExitStack
from unittest.mock import Mock
import importlib

import gymnasium as gym
import pytest
import torch
from tensordict import TensorDict

from embodichain.learning.rl.runtime import (
    _GymEnvironmentRuntime,
    _build_gym_environment,
    build_gym_policy_runtime,
)
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import RenderCfg
from embodichain.lab.visualization import VisualizationCfg


def _policy_config() -> dict:
    network = {
        "type": "mlp",
        "network_cfg": {"hidden_sizes": [8], "activation": "relu"},
    }
    return {
        "name": "actor_critic",
        "actor": network,
        "critic": network,
    }


class GymEnvironment:
    flattened_observation_space = gym.spaces.Box(-1.0, 1.0, shape=(3,))
    observation_space = gym.spaces.Dict(
        {"policy": gym.spaces.Box(-1.0, 1.0, shape=(1, 3))}
    )
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(1, 2))

    def __init__(self) -> None:
        self.closed = 0
        self.action_manager = SimpleNamespace(total_action_dim=2)

    def reset(self):
        return {"policy": torch.zeros(1, 3)}, {}

    def get_wrapper_attr(self, name):
        return getattr(self, name)

    def close(self) -> None:
        self.closed += 1


@pytest.mark.parametrize("composition", [None, {"discount": 0.9}])
@pytest.mark.parametrize("web", [False, True])
def test_gym_environment_applies_runtime_overrides(
    tmp_path, monkeypatch, composition, web
):
    gym_config = tmp_path / "gym.yaml"
    gym_config.write_text("id: Example\n", encoding="utf-8")
    env_cfg = SimpleNamespace(
        num_envs=8,
        sim_cfg=(
            SimulationManagerCfg(
                headless=True, render_cfg=RenderCfg(renderer="no-render")
            )
            if web
            else None
        ),
        profiler=None,
        rl_task=SimpleNamespace(reward_composition=composition),
    )
    built = GymEnvironment()
    monkeypatch.setattr(
        "embodichain.lab.gym.utils.gym_utils.config_to_cfg",
        lambda value, manager_modules, source_path=None: env_cfg,
    )
    monkeypatch.setattr(
        "embodichain.lab.gym.utils.registration.build_env",
        lambda env_id, base_env_cfg: built,
    )

    runtime = _build_gym_environment(
        {"trainer": {"gym_config": "gym.yaml"}, "policy": _policy_config()},
        simulation_device=torch.device("cpu"),
        num_envs=1,
        headless=not web,
        **({"visualization": VisualizationCfg(backend="dexsim-web")} if web else {}),
        renderer="hybrid",
        gpu_id=0,
        seed=17,
        config_dir=tmp_path,
    )

    assert runtime.env is built
    assert runtime.env_id == "Example"
    assert runtime.env_cfg.num_envs == 1
    assert runtime.env_cfg.seed == 17
    assert runtime.env_cfg.sim_cfg.sim_device == torch.device("cpu")
    assert runtime.env_cfg.sim_cfg.headless is True
    assert runtime.env_cfg.sim_cfg.web is web
    assert runtime.env_cfg.sim_cfg.render_cfg.renderer == "hybrid"


@pytest.mark.parametrize("authored", ["auto", "hybrid", "no-render"])
@pytest.mark.parametrize("override", [None, "fast-rt"])
def test_gym_runtime_preserves_task_renderer_when_override_is_omitted(
    tmp_path, monkeypatch, authored, override
) -> None:
    gym_config = tmp_path / "gym.yaml"
    gym_config.write_text("id: Example\n", encoding="utf-8")
    env_cfg = SimpleNamespace(
        num_envs=1,
        sim_cfg=SimulationManagerCfg(render_cfg=RenderCfg(renderer=authored)),
    )
    original_render_cfg = env_cfg.sim_cfg.render_cfg
    monkeypatch.setattr(
        "embodichain.lab.gym.utils.gym_utils.config_to_cfg",
        lambda value, manager_modules, source_path=None: env_cfg,
    )
    monkeypatch.setattr(
        "embodichain.lab.gym.utils.registration.build_env",
        lambda env_id, base_env_cfg: GymEnvironment(),
    )

    runtime = _build_gym_environment(
        {"trainer": {"gym_config": "gym.yaml"}},
        simulation_device=torch.device("cpu"),
        num_envs=None,
        headless=True,
        renderer=override,
        gpu_id=0,
        config_dir=tmp_path,
    )

    assert runtime.env_cfg.sim_cfg.render_cfg.renderer == (override or authored)
    if override is None:
        assert runtime.env_cfg.sim_cfg.render_cfg is original_render_cfg


@pytest.mark.parametrize(
    ("manager_dim", "action_dim"),
    [
        pytest.param(2, 2, id="managed-actions"),
        pytest.param(0, 17, id="humanoid-empty-manager"),
        pytest.param(None, 17, id="custom-actions-without-manager"),
    ],
)
def test_gym_runtime_uses_the_same_task_spaces_for_policy_build(
    monkeypatch, manager_dim, action_dim
):
    env = GymEnvironment()
    env.action_manager = (
        SimpleNamespace(total_action_dim=manager_dim)
        if manager_dim is not None
        else None
    )
    env.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1, action_dim))
    task = _GymEnvironmentRuntime(
        env=env,
        env_id="Example",
        env_cfg=SimpleNamespace(),
        gym_config={"id": "Example"},
        gym_config_path=SimpleNamespace(resolve=lambda: None),
    )
    monkeypatch.setattr(
        "embodichain.learning.rl.runtime._build_gym_environment",
        lambda *args, **kwargs: task,
    )

    runtime = build_gym_policy_runtime(
        {"trainer": {"gym_config": "gym.yaml"}, "policy": _policy_config()},
        device=torch.device("cpu"),
        num_envs=1,
        headless=True,
        renderer="hybrid",
        gpu_id=0,
    )

    assert runtime.env is env
    assert runtime.policy.actor[0].in_features == 3
    assert runtime.policy.actor[-1].out_features == action_dim
    sampled = runtime.policy(TensorDict({"obs": torch.zeros(1, 3)}, batch_size=[1]))
    assert sampled["action"].shape == env.action_space.shape
    assert torch.isfinite(sampled["action"]).all()


@pytest.mark.parametrize(
    "event_name,cameras,needs_renderer",
    [
        ("record_camera_data", None, True),
        ("record_camera_data_async", None, True),
        ("validation_cameras", [], False),
        ("validation_cameras", [{"uid": "validation"}], True),
    ],
)
@pytest.mark.parametrize("authored", ["auto", "no-render", "fast-rt"])
def test_active_trainer_cameras_reserve_renderer_before_environment_build(
    tmp_path, monkeypatch, event_name, cameras, needs_renderer, authored
) -> None:
    from embodichain.lab.gym.envs.managers import record
    from embodichain.lab.gym.envs.managers.cfg import EventCfg
    from embodichain.lab.sim import cfg as sim_cfg

    monkeypatch.setattr(sim_cfg, "DEFAULT_RENDERER", "auto")
    env_cfg = SimpleNamespace(
        num_envs=1,
        sim_cfg=SimulationManagerCfg(render_cfg=RenderCfg(renderer=authored)),
    )
    monkeypatch.setattr(
        "embodichain.learning.rl.runtime.load_config", lambda _: {"id": "Example"}
    )
    monkeypatch.setattr(
        "embodichain.lab.gym.utils.gym_utils.config_to_cfg",
        lambda *_args, **_kwargs: env_cfg,
    )

    def build(_id, *, base_env_cfg):
        assert base_env_cfg.sim_cfg.render_cfg.renderer == (
            "hybrid" if authored == "auto" and needs_renderer else authored
        )
        return object()

    monkeypatch.setattr("embodichain.lab.gym.utils.registration.build_env", build)
    monkeypatch.setattr(
        "embodichain.lab.sim.utility.render_utils.select_default_renderer",
        lambda _: "hybrid",
    )
    _build_gym_environment(
        {"trainer": {"gym_config": "task.yaml"}},
        simulation_device=torch.device("cpu"),
        num_envs=1,
        headless=True,
        renderer=None,
        gpu_id=0,
        trainer_events=[
            EventCfg(
                func=getattr(record, event_name),
                params={} if cameras is None else {"cameras": cameras},
            )
        ],
    )


def test_learning_environment_rejects_config_resource_collision():
    from embodichain.learning.rl.runtime import _build_learning_environment

    with pytest.raises(ValueError, match="config and resources overlap"):
        _build_learning_environment(
            {"trainer": {"learning_env": {"name": "Unused", "cfg": {"model": "file"}}}},
            device=torch.device("cpu"),
            num_envs=2,
            resources={"model": object()},
        )


def test_reward_discount_mismatch_rejects_before_simulator_construction(
    tmp_path, monkeypatch
):
    source = tmp_path / "gym.yaml"
    source.write_text("id: Example\n")
    monkeypatch.setattr(
        "embodichain.lab.gym.utils.gym_utils.config_to_cfg",
        lambda *args, **kwargs: SimpleNamespace(
            rl_task=SimpleNamespace(reward_composition={"discount": 0.9})
        ),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Simulator must not be built for inconsistent reward discounts")

    monkeypatch.setattr("embodichain.lab.gym.utils.registration.build_env", forbidden)
    with pytest.raises(ValueError, match="algorithm gamma"):
        _build_gym_environment(
            {
                "trainer": {"gym_config": str(source)},
                "algorithm": {"name": "ppo", "cfg": {"gamma": 0.99}},
            },
            simulation_device=torch.device("cpu"),
            num_envs=1,
            headless=True,
            renderer=None,
            gpu_id=0,
        )


@pytest.mark.parametrize("kind", ["learning", "gym"])
@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt])
def test_runtime_construction_failure_closes_environment(monkeypatch, kind, error_type):
    runtime = importlib.import_module("embodichain.learning.rl.runtime")
    env = GymEnvironment()
    fail_policy = Mock(side_effect=error_type("policy construction failed"))
    if kind == "learning":
        # Lightweight backends may expose a simulator while retaining close().
        env.sim = object()
        monkeypatch.setattr(
            runtime, "_build_learning_environment", Mock(return_value=("example", env))
        )
        monkeypatch.setattr(runtime, "_build_learning_policy", fail_policy)
        build = lambda: runtime.build_learning_policy_runtime(
            {"policy": {}}, device=torch.device("cpu"), num_envs=1
        )
    else:
        task = _GymEnvironmentRuntime(env, "example", None, {}, None)
        monkeypatch.setattr(runtime, "_build_gym_environment", Mock(return_value=task))
        monkeypatch.setattr(runtime, "_build_gym_policy", fail_policy)
        build = lambda: runtime.build_gym_policy_runtime(
            {"policy": _policy_config()},
            device=torch.device("cpu"),
            num_envs=1,
            headless=True,
            renderer=None,
            gpu_id=0,
        )

    with pytest.raises(error_type, match="policy construction failed"):
        build()
    assert env.closed == 1


def test_learning_runtime_close_keeps_protocol_signature(monkeypatch):
    runtime = importlib.import_module("embodichain.learning.rl.runtime")
    env = GymEnvironment()
    env.sim = object()
    monkeypatch.setattr(
        runtime, "_build_learning_environment", Mock(return_value=("example", env))
    )
    monkeypatch.setattr(runtime, "_build_learning_policy", Mock(return_value=object()))

    built = runtime.build_learning_policy_runtime(
        {"policy": {}}, device=torch.device("cpu"), num_envs=1
    )
    built.close()

    assert env.closed == 1


def test_resource_flush_failure_propagates_after_other_cleanup():
    from embodichain.learning.rl.runtime import _manage_resource

    close_environment = Mock()
    close_writer = Mock(side_effect=OSError("flush failed"))
    with pytest.raises(OSError, match="flush failed"):
        with ExitStack() as resources:
            _manage_resource(resources, close_environment, "environment")
            _manage_resource(resources, close_writer, "writer")
    close_environment.assert_called_once_with()
    close_writer.assert_called_once_with()


def test_differentiable_algorithm_defaults_mlp_to_orthogonal_init_without_mutating_config():
    from copy import deepcopy
    from embodichain.learning.rl.runtime import _resolve_policy_block_for_config

    base_policy = {
        "name": "actor_critic",
        "actor": {"type": "mlp", "network_cfg": {"hidden_sizes": [16, 8]}},
        "critic": {"type": "mlp", "network_cfg": {"hidden_sizes": [16, 8]}},
    }

    # Differentiable algorithms (apg, apg_actor_critic, hybrid_apg) default omitted orthogonal_init to True.
    for algo_name in ("apg", "apg_actor_critic", "hybrid_apg"):
        cfg = {
            "algorithm": {"name": algo_name, "cfg": {}},
            "policy": deepcopy(base_policy),
        }
        resolved = _resolve_policy_block_for_config(cfg)
        assert resolved["actor"]["network_cfg"]["orthogonal_init"] is True
        assert resolved["critic"]["network_cfg"]["orthogonal_init"] is True
        # Original config is never mutated.
        assert "orthogonal_init" not in cfg["policy"]["actor"]["network_cfg"]
        assert "orthogonal_init" not in cfg["policy"]["critic"]["network_cfg"]

    # Explicit opt-out (False) and explicit list are preserved.
    cfg_opt_out = {
        "algorithm": {"name": "apg_actor_critic", "cfg": {}},
        "policy": {
            "name": "actor_critic",
            "actor": {
                "type": "mlp",
                "network_cfg": {"hidden_sizes": [16], "orthogonal_init": False},
            },
            "critic": {
                "type": "mlp",
                "network_cfg": {"hidden_sizes": [16], "orthogonal_init": [1.0, 1.0]},
            },
        },
    }
    resolved_opt = _resolve_policy_block_for_config(cfg_opt_out)
    assert resolved_opt["actor"]["network_cfg"]["orthogonal_init"] is False
    assert resolved_opt["critic"]["network_cfg"]["orthogonal_init"] == [1.0, 1.0]

    # Non-differentiable algorithms (ppo) are untouched.
    cfg_ppo = {"algorithm": {"name": "ppo", "cfg": {}}, "policy": deepcopy(base_policy)}
    resolved_ppo = _resolve_policy_block_for_config(cfg_ppo)
    assert "orthogonal_init" not in resolved_ppo["actor"]["network_cfg"]
    assert "orthogonal_init" not in resolved_ppo["critic"]["network_cfg"]


def test_train_optional_seed_validation_and_policy_seed_isolation(monkeypatch):
    from gymnasium import spaces
    import numpy as np
    from embodichain.learning.rl import train as train_mod
    from embodichain.learning.rl import runtime as runtime_mod

    assert train_mod._optional_seed({"seed": 0}, "model_seed") is None
    assert train_mod._optional_seed({"model_seed": 42}, "model_seed") == 42
    with pytest.raises(ValueError, match="trainer.model_seed"):
        train_mod._optional_seed({"model_seed": True}, "model_seed")
    with pytest.raises(ValueError, match="trainer.rollout_seed"):
        train_mod._optional_seed({"rollout_seed": "7"}, "rollout_seed")

    # Building two learning runtimes with identical policy_seed produces identical weights,
    # while distinct policy_seeds produce distinct weights even with the same env seed.
    class _DummyLearningEnv:
        single_observation_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        single_action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        runtime_mod,
        "_build_learning_environment",
        lambda *args, **kwargs: ("dummy", _DummyLearningEnv()),
    )
    cfg = {
        "algorithm": {"name": "apg_actor_critic", "cfg": {}},
        "policy": {
            "name": "actor_critic",
            "actor": {"type": "mlp", "network_cfg": {"hidden_sizes": [16]}},
            "critic": {"type": "mlp", "network_cfg": {"hidden_sizes": [16]}},
        },
    }
    r1 = runtime_mod.build_learning_policy_runtime(
        cfg, device=torch.device("cpu"), num_envs=4, policy_seed=11
    )
    r2 = runtime_mod.build_learning_policy_runtime(
        cfg, device=torch.device("cpu"), num_envs=4, policy_seed=11
    )
    r3 = runtime_mod.build_learning_policy_runtime(
        cfg, device=torch.device("cpu"), num_envs=4, policy_seed=29
    )
    # Also verify orthogonal_init default took effect (zero bias on output layer).
    out_linear = [m for m in r1.policy.actor if isinstance(m, torch.nn.Linear)][-1]
    torch.testing.assert_close(out_linear.bias, torch.zeros_like(out_linear.bias))
    for p1, p2 in zip(r1.policy.parameters(), r2.policy.parameters()):
        assert torch.equal(p1, p2)
    assert any(
        not torch.equal(p1, p3)
        for p1, p3 in zip(r1.policy.parameters(), r3.policy.parameters())
    )


def test_rollout_seed_only_keeps_model_weights_anchored_to_seed(monkeypatch, tmp_path):
    """Setting only trainer.rollout_seed must not mutate initial policy weights."""
    from copy import deepcopy
    from types import SimpleNamespace
    from gymnasium import spaces
    import numpy as np
    from embodichain.learning.rl import train as train_mod
    from embodichain.learning.rl import runtime as runtime_mod

    class _DummyLearningEnv:
        single_observation_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        single_action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        num_envs = 2

        def close(self) -> None:
            pass

    seen_learning_calls: list[dict[str, object]] = []
    orig_build_learning = runtime_mod.build_learning_policy_runtime

    def _recording_learning(cfg_data, **kwargs):
        seen_learning_calls.append(dict(kwargs))
        return orig_build_learning(cfg_data, **kwargs)

    monkeypatch.setattr(
        runtime_mod,
        "_build_learning_environment",
        lambda *args, **kwargs: ("dummy", _DummyLearningEnv()),
    )
    monkeypatch.setattr(train_mod, "build_learning_policy_runtime", _recording_learning)

    class _StopAfterRuntime(RuntimeError):
        pass

    monkeypatch.setattr(
        train_mod,
        "build_algo",
        lambda *args, **kwargs: (_ for _ in ()).throw(_StopAfterRuntime("stop")),
    )

    base_cfg = {
        "trainer": {
            "learning_env": "dummy",
            "seed": 7,
            "device": "cpu",
            "num_envs": 2,
            "enable_eval": False,
        },
        "algorithm": {"name": "apg_actor_critic", "cfg": {}},
        "policy": {
            "name": "actor_critic",
            "actor": {"type": "mlp", "network_cfg": {"hidden_sizes": [8]}},
            "critic": {"type": "mlp", "network_cfg": {"hidden_sizes": [8]}},
        },
    }

    # Neither model_seed nor rollout_seed -> legacy omission of policy_seed.
    with pytest.raises(_StopAfterRuntime):
        train_mod._train_learning_env(
            deepcopy(base_cfg), config_path=tmp_path / "cfg.yaml", distributed=False
        )
    assert "policy_seed" not in seen_learning_calls[-1]

    # Varying rollout_seed alone -> policy_seed stays anchored to trainer.seed (7).
    cfg_r1 = deepcopy(base_cfg)
    cfg_r1["trainer"]["rollout_seed"] = 101
    with pytest.raises(_StopAfterRuntime):
        train_mod._train_learning_env(
            cfg_r1, config_path=tmp_path / "cfg.yaml", distributed=False
        )
    assert seen_learning_calls[-1]["policy_seed"] == 7

    cfg_r2 = deepcopy(base_cfg)
    cfg_r2["trainer"]["rollout_seed"] = 202
    with pytest.raises(_StopAfterRuntime):
        train_mod._train_learning_env(
            cfg_r2, config_path=tmp_path / "cfg.yaml", distributed=False
        )
    assert seen_learning_calls[-1]["policy_seed"] == 7

    # Gym path: varying rollout_seed alone passes policy_seed=seed+rank and preserves symlink parent.
    import json

    monkeypatch.chdir(tmp_path)
    seen_gym_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        train_mod,
        "build_gym_policy_runtime",
        lambda *args, **kwargs: (
            seen_gym_calls.append(dict(kwargs)),
            (_ for _ in ()).throw(_StopAfterRuntime("gym-stop")),
        ),
    )
    monkeypatch.setattr(
        train_mod, "SummaryWriter", lambda *a, **k: SimpleNamespace(close=lambda: None)
    )
    cfg_path = tmp_path / "agent.json"

    gym_base = {
        "trainer": {
            "gym_config": "env.yaml",
            "seed": 13,
            "enable_eval": False,
            "use_wandb": False,
            "num_envs": 2,
        },
        "runtime": {"device": "cpu"},
        "algorithm": {"name": "apg_actor_critic", "cfg": {}},
        "policy": {"name": "actor_critic"},
    }
    cfg_path.write_text(json.dumps(gym_base), encoding="utf-8")
    with pytest.raises(_StopAfterRuntime):
        train_mod.train_from_config(cfg_path, distributed=False)
    assert "policy_seed" not in seen_gym_calls[-1]
    assert seen_gym_calls[-1]["seed"] == 13
    assert seen_gym_calls[-1]["config_dir"] == cfg_path.parent

    gym_r = deepcopy(gym_base)
    gym_r["trainer"]["rollout_seed"] = 99
    cfg_path.write_text(json.dumps(gym_r), encoding="utf-8")
    with pytest.raises(_StopAfterRuntime):
        train_mod.train_from_config(cfg_path, distributed=False)
    assert seen_gym_calls[-1]["seed"] == 99
    assert seen_gym_calls[-1]["policy_seed"] == 13
