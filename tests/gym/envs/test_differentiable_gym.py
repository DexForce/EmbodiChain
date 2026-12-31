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

"""Check same-step reset, isolated rollout clocks and replay on real Gym scenes."""

from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path
from typing import Any

import pytest


@pytest.mark.subprocess_sim
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("kinematics", marks=pytest.mark.gpu),
        pytest.param("dynamics", marks=pytest.mark.gpu),
        "ndm",
    ],
)
def test_differentiable_gym_training(mode: str, tmp_path: Path) -> None:
    """Give NoRender its own process, independent of any existing renderer."""
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), mode],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert result.returncode == 0 and "transition checks passed" in result.stdout, (
        result.stdout + result.stderr
    )


def _exercise(mode: str) -> None:
    import torch
    import yaml
    from embodichain.lab.gym.utils.registration import discover_task_packages, build_env
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.learning.rl.train import train_from_config

    discover_task_packages()
    folder = (
        Path(__file__).resolve().parents[3]
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover"
    )
    suffix = ".fk" if mode == "kinematics" else ""
    config = yaml.safe_load((folder / f"env{suffix}.yaml").read_text())
    config.update(num_envs=2, max_episode_steps=3)
    env = build_env(config["id"], config_to_cfg(config))
    try:
        assert env.differentiation_spec.mode == mode
        env.reset(seed=11)
        clock = env.sim.spawn_result.get_simulation_step()
        action = torch.zeros((2, 3), device=env.device, requires_grad=True)
        env.step(action)
        env.reset(options={"reset_ids": [0]})
        obs, *_ = env.step(torch.zeros_like(action))
        (grad,) = torch.autograd.grad(obs[:, 0].sum(), action)
        assert grad[0].abs().sum() == 0 and grad[1, 0] > 0
        if mode == "kinematics":
            assert grad[1, 0].item() == pytest.approx(
                env.differentiation_spec.step_dt, rel=1e-5
            )
        env.detach_state()
        final_action = torch.zeros_like(action, requires_grad=True)
        live, _, _, truncated, info = env.step(final_action)
        assert truncated.tolist() == [False, True]
        assert info["terminal_observation_mask"].tolist() == [False, True]
        terminal = info["terminal_observation"]
        assert terminal.shape == live.shape == (2, 6)
        torch.testing.assert_close(terminal[0], live[0])
        assert not torch.allclose(terminal[1], live[1])
        assert env.elapsed_steps.tolist() == [2, 0]
        terminal[:, 0].sum().backward()
        assert (final_action.grad[:, 0] > 0).all()
        if mode == "kinematics":
            torch.testing.assert_close(
                final_action.grad[:, 0],
                torch.full((2,), env.differentiation_spec.step_dt, device=env.device),
                rtol=1e-5,
                atol=1e-6,
            )
        assert env.sim.spawn_result.get_simulation_step() == clock
    finally:
        env.close()
    del env

    # The last block is shorter. Both a checkpoint boundary and a block
    # interior encounter a time limit during the rollout.
    config_path = Path.cwd() / "hover.yaml"
    config_path.write_text(yaml.safe_dump(config))
    recipe = yaml.safe_load((folder / f"agents/apg{suffix}.yaml").read_text())
    recipe["trainer"].update(
        gym_config=str(config_path),
        num_envs=2,
        iterations=1,
        update_horizon=7,
        segment_length=2,
    )
    recipe["policy"].update(
        name="actor_critic",
        critic={
            "type": "mlp",
            "network_cfg": {"hidden_sizes": [16], "activation": "tanh"},
        },
    )
    recipe["algorithm"]["name"] = "apg_actor_critic"
    recipe["algorithm"]["cfg"].update(critic_epochs=1, critic_minibatches=1)
    if mode == "dynamics":
        recipe["trainer"]["adversarial_dr"]["adv_warmup_updates"] = 0
        recipe["trainer"]["adversarial_dr"]["update_mode"] = "normalized"
    results = []
    for rollout_mode in ("complete", "checkpointed_bptt"):
        recipe["trainer"]["rollout_mode"] = rollout_mode
        recipe_path = Path.cwd() / "train.yaml"
        recipe_path.write_text(yaml.safe_dump(recipe))
        summary = train_from_config(str(recipe_path))
        assert summary["global_step"] == 14
        metrics = summary["last_train_metrics"]
        assert metrics["train/skipped_update"] == 0
        if mode == "dynamics":
            assert metrics["train/adv_dr/steps_taken"] == 1
        results.append(metrics)
    for field in ("train/loss", "train/grad_norm", "train/critic_loss"):
        assert results[0][field] == pytest.approx(results[1][field], rel=1e-4, abs=1e-6)
    if mode == "dynamics":
        assert results[0]["train/adv_dr/mass/mean"] == pytest.approx(
            results[1]["train/adv_dr/mass/mean"], rel=1e-4, abs=1e-6
        )


def _exercise_nerd(work: Path) -> None:
    """Check NeRD history and gradients on an actual Scene without pretrained assets."""
    import torch
    from embodichain.lab.differentiation import DifferentiationCfg
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import (
        RenderCfg,
        NewtonPhysicsCfg,
        RobotCfg,
        JointDrivePropertiesCfg,
    )
    from embodichain.lab.gym.envs import EmbodiedEnvCfg
    from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
    from embodichain.extensions.solvers.physics.nerd._binding import NeRDBinding
    from embodichain.extensions.models.dynamics.nerd import (
        NeRDModel,
        NeRDModelCfg,
        export_model,
    )
    from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
    from embodichain.extensions.solvers.physics.nerd.provider import NeRDProvider

    class Cartpole(DifferentiableEnv):
        def _map_action(self, state, action):
            return {"joint_f": action.flatten()}

        def _observe(self, state, task):
            return state.physical["joint_q"].reshape(self.num_envs, 2)

        def _evaluate_transition(self, previous, action, successor, task):
            r = self._observe(successor, task)[:, 0]
            done = torch.zeros_like(r, dtype=torch.bool)
            return r, done, done, task, {}

    path = work / "cartpole.urdf"
    link = """<link name="{}"><inertial><mass value="1"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>"""
    path.write_text(
        '<robot name="cartpole"><link name="base"/>'
        + link.format("cart")
        + link.format("pole")
        + """
    <joint name="slider_to_cart" type="prismatic"><parent link="base"/><child link="cart"/><axis xyz="1 0 0"/><limit effort="10" velocity="5" lower="-1" upper="1"/></joint>
    <joint name="cart_to_pole" type="revolute"><parent link="cart"/><child link="pole"/><axis xyz="0 1 0"/><limit effort="10" velocity="5" lower="-3.14" upper="3.14"/></joint></robot>"""
    )
    robot = RobotCfg(
        uid="cartpole",
        fpath=str(path),
        build_pk_chain=False,
        joint_drive_props=JointDrivePropertiesCfg(
            drive_type="none", stiffness=0.0, damping=0.0
        ),
    )
    dt = 1 / 60

    def make(solver):
        return SimulationManagerCfg(
            headless=True,
            render_cfg=RenderCfg(renderer="no-render"),
            enable_ground_plane=False,
            arena_space=0.0,
            num_envs=2,
            physics_cfg=NewtonPhysicsCfg(
                device="cpu",
                physics_dt=dt,
                num_substeps=1,
                requires_grad=True,
                collision_cfg=None,
                solver_cfg=solver,
            ),
        )

    # Derive the test export signature from the exact prepared robot.
    sim = SimulationManager(make({"solver_type": "semi_implicit"}))
    try:
        sim.add_robot(robot)
        sim.prepare()
        meta = NeRDBinding.from_metadata(
            dict(sim.spawn_result.dynamics_metadata()), "cartpole"
        ).metadata(dt)
    finally:
        sim.close()
    torch.manual_seed(7)
    net = NeRDModel(
        NeRDModelCfg(
            input_dims={"states_embedding": 4, "joint_f": 2},
            output_dim=4,
            n_embd=12,
            n_head=3,
            n_layer=1,
            history_length=3,
            block_size=3,
            head_hidden_dims=(8,),
            attention_backend="math",
        )
    )
    export_model(work / "export", net, meta)
    solver = ProviderNewtonSolverCfg(
        provider_factory=NeRDProvider, options={"checkpoint": str(work / "export")}
    )
    env = Cartpole(
        EmbodiedEnvCfg(
            num_envs=2,
            sim_cfg=make(solver),
            robot=robot,
            sim_steps_per_control=1,
            differentiation=DifferentiationCfg(mode="ndm"),
        )
    )
    try:
        env.reset()
        action = torch.full((2, 2), 0.1, requires_grad=True)
        env.step(action)
        env.reset(options={"reset_ids": [0]})
        assert env._state.valid_history_lengths.tolist() == [0, 1]
        env.step(torch.zeros_like(action))[1].sum().backward()

        assert action.grad[0].abs().sum() == 0 and action.grad[1].abs().sum() > 0

    finally:
        env.close()


def test_differentiation_cfg_spec_and_scene_transition_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DifferentiationCfg/Spec, _SceneTransition target reordering, and contact_impulse."""
    from types import SimpleNamespace
    import torch
    import embodichain.lab
    from embodichain.lab.differentiation import (
        DIFF_MUJOCO_PARAM_KEYS,
        DiffPhysicsParamSpec,
        DifferentiationCfg,
        DifferentiationSpec,
    )
    from embodichain.lab.sim.diff import _transition as transition_mod

    assert embodichain.lab.differentiation.DifferentiationCfg is DifferentiationCfg
    assert "body_mass" in DIFF_MUJOCO_PARAM_KEYS

    # 1. DifferentiationSpec / DifferentiationCfg validation & deferred MISSING assembly.
    spec = DifferentiationSpec(
        "dynamics", "same_step", 0.02, signals={"contact_impulse"}
    )
    assert spec.signals == frozenset({"contact_impulse"})
    with pytest.raises(ValueError, match="step_dt"):
        DifferentiationSpec("kinematics", "same_step", -0.01)
    with pytest.raises(TypeError, match="booleans"):
        DifferentiationSpec("kinematics", "same_step", 0.02, recurrent_grad=1)  # type: ignore[arg-type]

    # Deferred MISSING assembly allows setting params/actuator_names before mode,
    # and validate() enforces mode spelling, non-dynamics exclusions, and uniqueness.
    deferred = DifferentiationCfg(
        actuator_names=("b", "a"),
        params=(
            {"group": "body_mass", "entity": 0, "name": "mass", "bounds": [0.5, 1.5]},
        ),
    )
    assert isinstance(deferred.params[0], DiffPhysicsParamSpec)
    assert deferred.params[0].bounds == (0.5, 1.5)
    deferred.mode = "dynamics"
    deferred.validate()
    with pytest.raises(ValueError, match="dynamics mode"):
        DifferentiationCfg(mode="kinematics", actuator_names=("a",))
    with pytest.raises(ValueError, match="differentiation\\.mode must be one of"):
        DifferentiationCfg(mode="dynamic")  # type: ignore[arg-type]
    bad_deferred = DifferentiationCfg(actuator_names=("a",))
    bad_deferred.mode = "kinematics"
    with pytest.raises(ValueError, match="dynamics mode"):
        bad_deferred.validate()
    bad_mode = DifferentiationCfg()
    bad_mode.mode = "dynamic"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="differentiation\\.mode must be one of"):
        bad_mode.validate()
    with pytest.raises(ValueError, match="Duplicate actuator_names"):
        DifferentiationCfg(mode="dynamics", actuator_names=("a", "a"))
    with pytest.raises(ValueError, match="Duplicate DiffPhysicsParamSpec"):
        DifferentiationCfg(
            mode="dynamics",
            params=(
                DiffPhysicsParamSpec("body_mass", 0, name="m"),
                DiffPhysicsParamSpec("body_mass", 1, name="m"),
            ),
        )

    # 2. _SceneTransition actuator_names reordering, wrench-only safety, excess columns,
    # and num_substeps=1 contact_impulse accumulation.
    class _FakeDynamics:
        device = torch.device("cpu")
        worlds = 2

        class param_spec:
            actuator_names = ("a", "b")

            @staticmethod
            def index(group: str, entity: Any) -> int:
                return int(entity)

            @staticmethod
            def patch(base, **grouped):
                return base

        @staticmethod
        def parameters():
            return {}

    fake_service = _FakeDynamics()
    seen_controls: list[dict[str, Any]] = []
    publish_calls: list[tuple[Any, list[str], Any, bool, bool]] = []

    class _FakeState:
        def __init__(self, physical=None, history=None, valid_history_lengths=None):
            self.physical = physical or {"body_q": torch.zeros(2, 7)}
            self.history = history or {}
            self.valid_history_lengths = valid_history_lengths

    class _FakeScene:
        topology_revision = 1
        functional_dynamics = fake_service

        def dynamics_metadata(self):
            return {"world_count": 2, "particle_count": 0, "solver_type": "dexuni"}

        def create_functional_state(self):
            return _FakeState()

        def functional_step(
            self, state, control, parameters=None, dt=0.01, publish=False
        ):
            seen_controls.append(dict(control))
            return _FakeState()

        def reset_functional_state(self, state, arenas, reset_state, publish=False):
            publish_calls.append(
                (state, list(arenas), reset_state, publish, torch.is_grad_enabled())
            )
            return _FakeState(
                {"body_q": torch.ones(2, 7), "arenas": torch.tensor([len(arenas)])}
            )

    sim = SimpleNamespace(
        num_envs=2,
        spawn_result=_FakeScene(),
        _spawn_scene=SimpleNamespace(arena_names=("env0", "env1")),
        sim_config=SimpleNamespace(
            physics_dt=0.02,
            physics_cfg=SimpleNamespace(num_substeps=1),
        ),
    )
    import dexsim.engine.newton_physics as dex_np

    monkeypatch.setattr(dex_np, "PureMuJoCoFunctionalDynamics", _FakeDynamics)
    monkeypatch.setattr(
        dex_np,
        "DifferentiableContactView",
        SimpleNamespace(
            from_state=lambda _s: SimpleNamespace(
                normal_force=torch.tensor([[1.0, 2.0], [3.0, 4.0]])
            )
        ),
    )

    tr = transition_mod._SceneTransition(
        sim,
        DifferentiationCfg(mode="dynamics", actuator_names=("b", "a")),
        intervals=2,
    )
    # Reordered target maps ("b", "a") -> native ("a", "b").
    _, signals = tr.advance(
        tr.initial, {"target": torch.tensor([[10.0, 20.0], [30.0, 40.0]])}
    )
    torch.testing.assert_close(
        seen_controls[0]["target"], torch.tensor([[20.0, 10.0], [40.0, 30.0]])
    )
    # 2 intervals * dt(0.02) * sum([1+2, 3+4]) = [0.12, 0.28].
    torch.testing.assert_close(signals["contact_impulse"], torch.tensor([0.12, 0.28]))

    # Wrench-only and target=None must succeed without KeyError/AttributeError.
    tr.advance(tr.initial, {"wrench": torch.zeros(2, 1, 6)})
    tr.advance(tr.initial, {"target": None, "wrench": torch.zeros(2, 1, 6)})

    # Excess target columns must raise ValueError instead of silent truncation.
    with pytest.raises(ValueError, match="actuator columns"):
        tr.advance(tr.initial, {"target": torch.zeros(2, 4)})

    # A callable control is evaluated once per interval on that interval's state,
    # with the same validation and target reordering as a held control.
    seen_controls.clear()
    visited: list[tuple[Any, int]] = []

    def interval_control(interval_state: Any, interval: int) -> dict[str, torch.Tensor]:
        visited.append((interval_state, interval))
        return {"target": torch.tensor([[1.0, 2.0], [3.0, 4.0]]) + interval}

    tr.advance(tr.initial, interval_control)
    assert [interval for _, interval in visited] == [0, 1]
    assert visited[0][0] is tr.initial and visited[1][0] is not tr.initial
    torch.testing.assert_close(
        seen_controls[1]["target"], torch.tensor([[3.0, 2.0], [5.0, 4.0]])
    )
    with pytest.raises(ValueError, match="target and/or wrench"):
        tr.advance(tr.initial, lambda _state, _interval: {"joint_f": torch.zeros(2)})

    # publish() forwards the detached state to reset_functional_state(publish=True)
    # under no_grad without touching the state's autograd graph.
    grad_q = torch.ones((2, 7), requires_grad=True)
    live_dyn_state = _FakeState(physical={"body_q": grad_q * 2.0})
    publish_calls.clear()
    tr.publish(live_dyn_state)
    assert len(publish_calls) == 1
    pub_state, pub_arenas, pub_reset, pub_flag, pub_grad_enabled = publish_calls[0]
    assert pub_state is live_dyn_state and pub_reset is live_dyn_state
    assert pub_arenas == ["env0", "env1"] and pub_flag is True
    assert pub_grad_enabled is False
    assert live_dyn_state.physical["body_q"].requires_grad

    # Topology revision change must invalidate check_current() and publish() immediately.
    sim.spawn_result.topology_revision = 2
    with pytest.raises(RuntimeError, match="Differentiable scene changed"):
        tr.check_current()
    with pytest.raises(RuntimeError, match="Differentiable scene changed"):
        tr.publish(live_dyn_state)

    # 3. Kinematics partial reset must remap Spawn arenas -> Newton worlds even when
    # Spawn replica order differs from Newton world indices.
    monkeypatch.setattr(
        transition_mod,
        "_newton_fk",
        lambda _model, q, qd: (q.clone(), qd.clone()),
    )
    kin_scene = SimpleNamespace(
        topology_revision=1,
        handles={
            "h0": SimpleNamespace(
                arena_name="arena_0", _physics_binding=SimpleNamespace(world_index=0)
            ),
            "h1": SimpleNamespace(
                arena_name="arena_1", _physics_binding=SimpleNamespace(world_index=2)
            ),
            "h2": SimpleNamespace(
                arena_name="arena_2", _physics_binding=SimpleNamespace(world_index=1)
            ),
        },
        dynamics_metadata=lambda: {
            "world_count": 3,
            "particle_count": 0,
            "solver_type": "dexuni",
            "joint_world": torch.tensor([0, 1, 2]),
            "joint_q_start": torch.tensor([0, 1, 2, 3]),
            "joint_qd_start": torch.tensor([0, 1, 2, 3]),
            "body_world": torch.tensor([0, 1, 2]),
        },
        dynamics_snapshot=lambda: _FakeState(
            physical={
                "joint_q": torch.tensor([10.0, 20.0, 30.0]),
                "joint_qd": torch.zeros(3),
            }
        ),
    )
    kin_sim = SimpleNamespace(
        num_envs=3,
        spawn_result=kin_scene,
        _spawn_scene=SimpleNamespace(arena_names=("arena_0", "arena_1", "arena_2")),
        differentiable_runtime=SimpleNamespace(model=object()),
        sim_config=SimpleNamespace(
            physics_dt=0.02,
            physics_cfg=SimpleNamespace(num_substeps=1),
        ),
    )
    kin_tr = transition_mod._SceneTransition(
        kin_sim, DifferentiationCfg(mode="kinematics"), intervals=1
    )
    live_q = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    live_state = _FakeState(
        physical={
            "joint_q": live_q,
            "joint_qd": torch.zeros(3),
            "body_q": live_q,
            "body_qd": torch.zeros(3),
        }
    )
    # Reset Spawn env 1 (arena_1 -> Newton world 2); worlds 0 and 1 must keep values & grads.
    after_reset = kin_tr.reset_rows(live_state, torch.tensor([1]), (1,))
    torch.testing.assert_close(
        after_reset.physical["joint_q"], torch.tensor([1.0, 2.0, 30.0])
    )
    (grad_q,) = torch.autograd.grad(after_reset.physical["joint_q"].sum(), live_q)
    torch.testing.assert_close(grad_q, torch.tensor([1.0, 1.0, 0.0]))
    with pytest.raises(ValueError, match="Kinematics has no live scene state"):
        kin_tr.publish(live_state)


def test_managed_differentiable_env_renderer_events_and_reset_boundaries() -> None:
    """Verify NoRender/Viser/sync_to_renderer/add_events guards and reset edge cases on CPU."""
    import torch
    from types import SimpleNamespace
    from embodichain.lab.differentiation import DifferentiationCfg, DifferentiationSpec
    from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv, EmbodiedEnvCfg
    from embodichain.lab.gym.envs.episode_context import EpisodeContext
    from embodichain.lab.sim.cfg import NewtonPhysicsCfg
    from embodichain.lab.sim.sim_manager import SimulationManagerCfg
    from embodichain.lab.visualization.cfg import VisualizationCfg

    def make_cfg(**sim_kwargs: Any) -> EmbodiedEnvCfg:
        physics = NewtonPhysicsCfg(
            requires_grad=True,
            solver_cfg={"solver_type": "semi_implicit"},
            use_cuda_graph=False,
            sync_to_renderer=sim_kwargs.pop("sync_to_renderer", False),
        )
        return EmbodiedEnvCfg(
            num_envs=3,
            differentiation=DifferentiationCfg(mode="kinematics"),
            sim_cfg=SimulationManagerCfg(
                physics_cfg=physics,
                num_envs=3,
                headless=True,
                **sim_kwargs,
            ),
        )

    with pytest.raises(ValueError, match="headless NoRender"):
        DifferentiableEnv(make_cfg(visualization=VisualizationCfg(backend="viser")))
    with pytest.raises(ValueError, match="headless NoRender"):
        DifferentiableEnv(make_cfg(sync_to_renderer=True))
    with pytest.raises(ValueError, match="DifferentiableEnv"):
        EmbodiedEnv(make_cfg())

    # Interval control fails fast in _setup_scene under kinematics mode.
    class _KinematicsIntervalEnv(DifferentiableEnv):
        _interval_control = True

    with pytest.raises(ValueError, match="per-interval control"):
        _KinematicsIntervalEnv(make_cfg())

    # Bare managed env to exercise add_events and empty/non-contiguous/all-done resets.
    env = object.__new__(DifferentiableEnv)
    env._managed = True
    env._closed = False
    env._started = True
    env._replaying = False
    env._num_envs = 3
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env.episode_context = EpisodeContext(num_envs=3, device=torch.device("cpu"))
    env._elapsed_steps = torch.tensor([5, 6, 7], dtype=torch.long)
    env._state = SimpleNamespace(
        physical={"x": torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)},
        history={},
        valid_history_lengths=None,
    )
    env._task_state = {"goal": torch.tensor([[10.0], [20.0], [30.0]])}
    env._obs = env._state.physical["x"].clone()
    env._component_generators = {"differentiation": torch.Generator().manual_seed(0)}
    env._initial_task_state = lambda ids, _rng: {
        "goal": ids.to(torch.float32).unsqueeze(-1) * 100.0
    }
    env._observe = lambda state, task: state.physical["x"] + 0.0 * task["goal"]

    class _MockExec:
        stale = False

        def check_current(self) -> None:
            if self.stale:
                raise RuntimeError("Differentiable scene changed.")

        def reset_rows(self, state, ids, rows):
            self.check_current()
            if len(rows) == 3:
                return SimpleNamespace(
                    physical={"x": torch.zeros(3, 1)},
                    history={},
                    valid_history_lengths=None,
                )
            mask = torch.zeros(3, dtype=torch.bool)
            mask[ids] = True
            return SimpleNamespace(
                physical={
                    "x": torch.where(
                        mask[:, None], torch.zeros(3, 1), state.physical["x"]
                    )
                },
                history={},
                valid_history_lengths=None,
            )

    env._executor = _MockExec()
    env.differentiation_spec = DifferentiationSpec(
        "kinematics", "same_step", 0.02, checkpoint_replay=True
    )

    # add_events rejects non-empty events on managed differentiable env.
    with pytest.raises(ValueError, match="events"):
        env.add_events({"rand": object()})
    env.add_events({})  # empty is a no-op

    # Empty reset_ids leaves state and counters unchanged.
    obs_empty, _ = env.reset(options={"reset_ids": []})
    torch.testing.assert_close(obs_empty, torch.tensor([[1.0], [2.0], [3.0]]))
    assert env._elapsed_steps.tolist() == [5, 6, 7]

    # Non-contiguous unsorted reset_ids=[2, 0] preserves row 1's graph & counter.
    obs_part, _ = env.reset(options={"reset_ids": [2, 0]})
    torch.testing.assert_close(obs_part, torch.tensor([[0.0], [2.0], [0.0]]))
    assert obs_part.requires_grad
    assert env._elapsed_steps.tolist() == [0, 6, 0]
    assert env._task_state["goal"].squeeze(-1).tolist() == [0.0, 20.0, 200.0]

    # Simultaneous all-done full reset resets every row and detaches graph.
    obs_full, _ = env.reset(options={"reset_ids": [2, 0, 1]})
    torch.testing.assert_close(obs_full, torch.zeros(3, 1))
    assert not obs_full.requires_grad
    assert env._elapsed_steps.tolist() == [0, 0, 0]

    # Checkpoint capture/restore preserves history, valid_history_lengths, and int task state.
    class _StateObj:
        def __init__(self, physical, history, valid_history_lengths):
            self.physical = physical
            self.history = history
            self.valid_history_lengths = valid_history_lengths

    env._state = _StateObj(
        {"x": torch.tensor([[1.0], [2.0], [3.0]])},
        {"h": torch.tensor([[4.0], [5.0], [6.0]])},
        torch.tensor([1, 2, 3], dtype=torch.long),
    )
    env._task_state = {
        "goal": torch.tensor([[10.0], [20.0], [30.0]]),
        "phase": torch.tensor([0, 1, 2], dtype=torch.long),
    }
    env._elapsed_steps = torch.tensor([2, 3, 4], dtype=torch.long)
    tensors, meta = env.capture_checkpoint_state()
    assert len(tensors) == 3  # x, h, goal (int phase stays in metadata)
    restored_obs = env.restore_checkpoint_state(
        tuple(t.detach().clone().requires_grad_(True) for t in tensors), meta
    )
    assert restored_obs.requires_grad
    assert env._state.valid_history_lengths.tolist() == [1, 2, 3]
    assert env._task_state["phase"].tolist() == [0, 1, 2]
    assert env._elapsed_steps.tolist() == [2, 3, 4]
    env._state.valid_history_lengths.zero_()
    env.restore_checkpoint_state(tensors, meta)
    assert env._state.valid_history_lengths.tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="Incompatible functional checkpoint"):
        env.restore_checkpoint_state(tensors, {**meta, "binding": -1})

    # BaseException in reset() aborts EpisodeContext initialization and clears _started.
    orig_init_task = env._initial_task_state

    def _interrupt_init(_ids, _rng):
        raise KeyboardInterrupt("reset interrupted")

    env._initial_task_state = _interrupt_init
    with pytest.raises(KeyboardInterrupt, match="reset interrupted"):
        env.reset()
    assert not env._started
    env._initial_task_state = orig_init_task
    env._started = True

    # Stale scene revision and _closed must guard detach_state & physics param accessors.
    env._executor.stale = True
    for fn in (
        env.detach_state,
        env.physics_param_bounds,
        env.default_physics_params,
        lambda: env.set_physics_params(None),
    ):
        with pytest.raises(RuntimeError, match="Differentiable scene changed"):
            fn()
    env._executor.stale = False
    env._closed = True
    for fn in (
        env.detach_state,
        env.physics_param_bounds,
        env.default_physics_params,
        lambda: env.set_physics_params(None),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            fn()


def test_managed_env_initial_physical_state_graph_mode_and_ppo_hooks() -> None:
    """Verify _initial_physical_state, branchless graph_capture_mode reset, and PPO rollout hooks."""
    from types import SimpleNamespace
    import torch
    from embodichain.lab.differentiation import DifferentiationSpec
    from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
    from embodichain.lab.gym.envs.episode_context import EpisodeContext
    from embodichain.learning.rl.utils.helper import _resolve_rollout_hooks

    class _StateObj:
        def __init__(self, physical, history=None, valid_history_lengths=None):
            self.physical = physical
            self.history = {} if history is None else history
            self.valid_history_lengths = valid_history_lengths

    class _MockExec:
        def __init__(self) -> None:
            self.initial = _StateObj({"x": torch.zeros(3, 1)})

        def check_current(self) -> None:
            pass

        def reset_rows(self, state, ids, rows, *, reset_state=None):
            tpl = self.initial if reset_state is None else reset_state
            if len(rows) == 3:
                return _StateObj({"x": tpl.physical["x"].detach().clone()})
            mask = torch.zeros(3, dtype=torch.bool)
            mask[ids] = True
            return _StateObj(
                {
                    "x": torch.where(
                        mask[:, None], tpl.physical["x"].detach(), state.physical["x"]
                    )
                }
            )

        def reset_rows_branchless(self, state, done_mask, *, reset_state=None):
            tpl = self.initial if reset_state is None else reset_state
            return _StateObj(
                {
                    "x": torch.where(
                        done_mask[:, None],
                        tpl.physical["x"].detach(),
                        state.physical["x"],
                    )
                }
            )

    env = object.__new__(DifferentiableEnv)
    env._managed = True
    env._closed = False
    env._started = True
    env._replaying = False
    env.graph_capture_mode = False
    env._num_envs = 3
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env.episode_context = EpisodeContext(num_envs=3, device=torch.device("cpu"))
    env._all_env_ids = torch.arange(3, dtype=torch.long)
    env._elapsed_steps = torch.tensor([5, 6, 7], dtype=torch.long)
    env._state = _StateObj(
        {"x": torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)}
    )
    env._task_state = {"goal": torch.tensor([[10.0], [20.0], [30.0]])}
    env._obs = env._state.physical["x"].clone()
    env._component_generators = {"differentiation": torch.Generator().manual_seed(7)}
    env._executor = _MockExec()
    env.differentiation_spec = DifferentiationSpec(
        "dynamics", "same_step", 0.01, checkpoint_replay=True
    )
    env._initial_physical_state = lambda ids, rng, base: _StateObj(
        {"x": torch.tensor([[100.0], [200.0], [300.0]])}
    )
    env._initial_task_state = lambda ids, rng: {
        "goal": ids.to(torch.float32).unsqueeze(-1) + 50.0
    }
    env._observe = lambda state, task: state.physical["x"] + 0.0 * task["goal"]

    # 1. Partial reset applies custom _initial_physical_state only to selected rows
    #    and keeps unselected row 1 connected to autograd.
    obs_part, _ = env.reset(options={"reset_ids": [0, 2]})
    torch.testing.assert_close(obs_part, torch.tensor([[100.0], [2.0], [300.0]]))
    assert obs_part.requires_grad
    assert env._elapsed_steps.tolist() == [0, 6, 0]

    # 2. Branchless CUDA-graph auto-reset merges done rows without host sync and
    #    preserves unselected row gradients while omitting host RNG state in capture.
    env._state = _StateObj(
        {"x": torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)}
    )
    env._obs = env._state.physical["x"]
    env._elapsed_steps = torch.tensor([4, 5, 6], dtype=torch.long)
    env.graph_capture_mode = True
    obs_after = env._branchless_auto_reset(torch.tensor([False, True, False]))
    torch.testing.assert_close(obs_after, torch.tensor([[1.0], [200.0], [3.0]]))
    assert obs_after.requires_grad
    assert env._elapsed_steps.tolist() == [4, 0, 6]
    tensors, meta = env.capture_checkpoint_state()
    assert meta["rng"] is None
    env.restore_checkpoint_state(tensors, meta)

    # 3. Managed DifferentiableEnv disables shared EmbodiedEnv rollout hooks so
    #    SyncCollector populates reward/done itself when running PPO/GRPO.
    assert _resolve_rollout_hooks(env) == (None, None)

    # 4. Interval control replaces _map_action, threads task memory through the
    #    intervals and hands the last memory to _evaluate_transition.
    def advance(state, control):
        for interval in range(3):
            step = control(state, interval)["wrench"]
            state = _StateObj({"x": state.physical["x"] + step})
        return state, {}

    def map_interval_action(state, action, task, interval):
        gain = task["gain"] + 1.0
        return {"wrench": gain * action}, {**task, "gain": gain}

    def evaluate(previous, action, successor, task):
        done = torch.zeros(3, dtype=torch.bool)
        return successor.physical["x"][:, 0], done, done, task, {}

    env.graph_capture_mode = False
    env._interval_control = True
    env.cfg = SimpleNamespace(ignore_terminations=False)
    env.single_action_space = SimpleNamespace(shape=(1,))
    env.max_episode_steps = 100
    env._elapsed_steps = torch.zeros(3, dtype=torch.long)
    env._state = _StateObj({"x": torch.zeros(3, 1)})
    env._task_state = {"gain": torch.zeros(3, 1)}
    env._executor.advance = advance
    env._map_action = lambda state, action: pytest.fail("held control was used")
    env._map_interval_action = map_interval_action
    env._evaluate_transition = evaluate
    env._observe = lambda state, task: state.physical["x"]
    action = torch.ones(3, 1, requires_grad=True)
    _, reward, _, _, _ = env.step(action)
    # Gains 1, 2 and 3 over the three intervals.
    torch.testing.assert_close(reward, torch.full((3,), 6.0))
    torch.testing.assert_close(env._task_state["gain"], torch.full((3, 1), 3.0))
    (grad,) = torch.autograd.grad(reward.sum(), action)
    torch.testing.assert_close(grad, torch.full((3, 1), 6.0))


def test_managed_env_camera_observations_and_graph_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _camera_observations setup gates, _camera_observation(), and CUDA graph guard."""
    from types import SimpleNamespace
    import torch
    from tensordict import TensorDict
    from embodichain.lab.differentiation import DifferentiationCfg
    from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv, EmbodiedEnvCfg
    from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg
    from embodichain.lab.sim.sim_manager import SimulationManagerCfg

    def make_env_cfg(
        *,
        mode: str = "dynamics",
        enable_sensor: bool = True,
        renderer: str = "raster",
    ) -> EmbodiedEnvCfg:
        if mode == "dynamics":
            solver_cfg: dict[str, Any] = {
                "solver_type": "dexuni",
                "adjoint": {"enabled": True},
            }
        else:
            solver_cfg = {"solver_type": "semi_implicit"}
        physics = NewtonPhysicsCfg(
            requires_grad=True,
            solver_cfg=solver_cfg,
            use_cuda_graph=False,
            sync_to_renderer=False,
        )
        return EmbodiedEnvCfg(
            num_envs=2,
            enable_sensor=enable_sensor,
            differentiation=DifferentiationCfg(mode=mode),
            sim_cfg=SimulationManagerCfg(
                physics_cfg=physics,
                num_envs=2,
                headless=True,
                render_cfg=RenderCfg(renderer=renderer),
            ),
        )

    class _OptInCameraEnv(DifferentiableEnv):
        _camera_observations = True

        def _sensor_configs(self) -> list[Any]:
            return [SimpleNamespace(uid="camera")] if self._fake_has_sensors else []

    class _PlainEnv(DifferentiableEnv):
        def _sensor_configs(self) -> list[Any]:
            return [SimpleNamespace(uid="camera")]

    setup_calls: list[bool] = []
    monkeypatch.setattr(
        EmbodiedEnv,
        "_setup_scene",
        lambda self, **kwargs: setup_calls.append(self._reads_cameras),
    )

    def run_setup(
        env_cls: type[DifferentiableEnv], cfg: EmbodiedEnvCfg, *, sensors: bool = True
    ) -> DifferentiableEnv:
        env = object.__new__(env_cls)
        env.cfg = cfg
        env._fake_has_sensors = sensors
        env.sim = SimpleNamespace(
            has_native_renderer=(cfg.sim_cfg.render_cfg.renderer != "no-render")
        )
        env._setup_scene()
        return env

    # 1. Task without _camera_observations rejects configured sensors.
    with pytest.raises(ValueError, match="sensor"):
        run_setup(_PlainEnv, make_env_cfg(renderer="raster"))

    # 2. Opt-in task with sensors rejects no-render and kinematics mode.
    with pytest.raises(ValueError, match="native renderer"):
        run_setup(_OptInCameraEnv, make_env_cfg(renderer="no-render"))
    with pytest.raises(ValueError, match="kinematics mode"):
        run_setup(_OptInCameraEnv, make_env_cfg(mode="kinematics", renderer="raster"))

    # 3. Opt-in task with sensors and native renderer enables _reads_cameras.
    setup_calls.clear()
    cam_env = run_setup(_OptInCameraEnv, make_env_cfg(renderer="raster"), sensors=True)
    assert cam_env._reads_cameras is True
    assert setup_calls == [True]

    # 4. Opt-in task without sensors leaves _reads_cameras=False and accepts no-render.
    no_cam_env = run_setup(
        _OptInCameraEnv,
        make_env_cfg(enable_sensor=False, renderer="no-render"),
        sensors=False,
    )
    assert no_cam_env._reads_cameras is False

    # 5. graph_capture_mode refuses True when _reads_cameras is True and allows it otherwise.
    cam_env.graph_capture_mode = False
    assert cam_env.graph_capture_mode is False
    with pytest.raises(RuntimeError, match="Camera observations cannot be captured"):
        cam_env.graph_capture_mode = True
    assert cam_env.graph_capture_mode is False

    no_cam_env.graph_capture_mode = True
    assert no_cam_env.graph_capture_mode is True

    # 6. _camera_observation requires _reads_cameras=True; when active it publishes,
    #    syncs render state, and reads sensors in order under no_grad without detaching state.
    with pytest.raises(RuntimeError, match="_camera_observation requires"):
        no_cam_env._camera_observation(SimpleNamespace())

    call_log: list[tuple[str, bool]] = []
    grad_tensor = torch.ones((2, 3), requires_grad=True)
    state = SimpleNamespace(physical={"joint_q": grad_tensor * 3.0})
    fake_obs = TensorDict(
        {"camera": TensorDict({"color": torch.zeros((2, 4, 4, 3))}, batch_size=[2])},
        batch_size=[2],
    )
    cam_env._executor = SimpleNamespace(
        publish=lambda s: (
            call_log.append(("publish", torch.is_grad_enabled()))
            if s is state
            else pytest.fail("unexpected state")
        )
    )
    cam_env.sim = SimpleNamespace(
        sync_render_state=lambda: call_log.append(("sync", torch.is_grad_enabled()))
    )
    cam_env._get_sensor_obs = lambda: (
        call_log.append(("read", torch.is_grad_enabled())),
        fake_obs,
    )[1]

    obs = cam_env._camera_observation(state)
    assert obs is fake_obs
    assert call_log == [("publish", False), ("sync", False), ("read", False)]
    assert state.physical["joint_q"].requires_grad


def test_differentiable_trainer_and_collector_spec_guards(tmp_path: Path) -> None:
    """Verify CPU contract rejections in train_from_config, Trainer, Strategy, and Collector."""
    import gymnasium as gym
    import numpy as np
    import torch
    import yaml
    from embodichain.lab.differentiation import DifferentiationSpec
    from embodichain.learning.rl import (
        AdaptiveTruncatedBPTTStrategy,
        AdversarialDRCfg,
        DifferentiableTrainer,
        DifferentiableTrainerCfg,
    )
    from embodichain.learning.rl.algo import (
        APG,
        APGCfg,
        APGActorCritic,
        APGActorCriticCfg,
    )
    from embodichain.learning.rl.collector import DifferentiableCollector
    from embodichain.learning.rl.policies import ActorCritic, ActorOnly
    from embodichain.learning.rl.train import train_from_config

    # train_from_config rejects simultaneous learning_env and gym_config.
    conflict_cfg = tmp_path / "conflict.yaml"
    conflict_cfg.write_text(
        yaml.safe_dump({"trainer": {"learning_env": {"name": "x"}, "gym_config": "y"}})
    )
    with pytest.raises(ValueError, match="Select exactly one"):
        train_from_config(str(conflict_cfg))

    class _SpecEnv:
        def __init__(
            self, spec: DifferentiationSpec, step_info: dict[str, Any] | None = None
        ):
            self.num_envs = 2
            self.device = torch.device("cpu")
            self.single_observation_space = gym.spaces.Box(-10, 10, (2,), np.float32)
            self.single_action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
            self.differentiation_spec = spec
            self._step_info = step_info or {}
            self._s = torch.zeros(2, 2)

        def reset(self, seed=None, options=None):
            self._s = torch.zeros(2, 2)
            return self._s, {}

        def step(self, action):
            self._s = self._s + action.expand(-1, 2)
            done = torch.zeros(2, dtype=torch.bool)
            return (
                self._s,
                -(self._s.square().sum(-1)),
                done,
                done,
                dict(self._step_info),
            )

        def detach_state(self):
            self._s = self._s.detach()
            return self._s

        def close(self):
            pass

    actor_only = ActorOnly(2, 1, torch.device("cpu"), actor=torch.nn.Linear(2, 1))
    apg = APG(APGCfg(device="cpu"), actor_only)
    ac_pol = ActorCritic(
        2,
        1,
        torch.device("cpu"),
        actor=torch.nn.Linear(2, 1),
        critic=torch.nn.Linear(2, 1),
    )
    apg_ac = APGActorCritic(APGActorCriticCfg(device="cpu"), ac_pol)

    # Reject deferred lifecycle & non-recurrent gradients.
    with pytest.raises(ValueError, match="recurrent gradients"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(segment_length=2),
            _SpecEnv(
                DifferentiationSpec(
                    "kinematics", "deferred", 0.02, recurrent_grad=False
                )
            ),
            actor_only,
            apg,
        )
    # Reject APGActorCritic when terminal_batch=False on same_step.
    with pytest.raises(ValueError, match="terminal observation batch"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(segment_length=2),
            _SpecEnv(
                DifferentiationSpec(
                    "kinematics", "same_step", 0.02, terminal_batch=False
                )
            ),
            ac_pol,
            apg_ac,
        )
    # Reject plain APG when signals declare validity/continuation masks.
    with pytest.raises(ValueError, match="apg_actor_critic"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(segment_length=2),
            _SpecEnv(
                DifferentiationSpec(
                    "ndm", "same_step", 0.02, terminal_batch=True, signals={"valid"}
                )
            ),
            actor_only,
            apg,
        )
    # Reject Grad-AdvDR when physics_params=False.
    with pytest.raises(ValueError, match="physical parameter support"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(
                segment_length=2, adversarial_dr=AdversarialDRCfg(enabled=True)
            ),
            _SpecEnv(
                DifferentiationSpec("dynamics", "same_step", 0.02, physics_params=False)
            ),
            actor_only,
            apg,
        )
    # Reject AHAC contact_threshold when contact_metric_key is missing from spec.signals.
    with pytest.raises(ValueError, match="contact_impulse"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(rollout_mode="ahac", segment_length=2),
            _SpecEnv(DifferentiationSpec("dynamics", "same_step", 0.02)),
            actor_only,
            apg,
            bptt_strategy=AdaptiveTruncatedBPTTStrategy(contact_threshold=5.0),
        )

    # DifferentiableCollector rejects deferred reset, terminal_env_ids, and bad terminal shape.
    for info, exc_type, match in (
        ({"requires_reset_after_backward": True}, RuntimeError, "Deferred reset"),
        (
            {
                "terminal_observation": torch.zeros(2, 2),
                "terminal_env_ids": torch.tensor([0]),
            },
            ValueError,
            "without terminal_env_ids",
        ),
        (
            {"terminal_observation": torch.zeros(1, 2)},
            ValueError,
            "cover every environment",
        ),
    ):
        col = DifferentiableCollector(
            _SpecEnv(
                DifferentiationSpec("kinematics", "same_step", 0.02), step_info=info
            ),
            actor_only,
            torch.device("cpu"),
        )
        col.reset()
        with pytest.raises(exc_type, match=match):
            col.collect(1, deterministic=True)


def test_controlled_joints_and_dynamics_view_contracts() -> None:
    """Verify DifferentiationCfg.controlled_joints, DifferentiableDynamicsView, and scatter binding."""
    import types
    import mujoco
    import numpy as np
    import torch
    from embodichain.lab.differentiation import DifferentiationCfg
    from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
    from embodichain.lab.sim.diff import DifferentiableDynamicsView
    from embodichain.lab.sim.diff._transition import _SceneTransition

    # 1. Config validation for controlled_joints.
    cfg = DifferentiationCfg(mode="dynamics", controlled_joints=("j1", "j2"))
    assert cfg.controlled_joints == ("j1", "j2")

    with pytest.raises(ValueError, match="not both"):
        DifferentiationCfg(
            mode="dynamics",
            actuator_names=("a0",),
            controlled_joints=("j1",),
        )
    with pytest.raises(ValueError, match="dynamics mode"):
        DifferentiationCfg(mode="kinematics", controlled_joints=("j1",))
    with pytest.raises(ValueError, match="Duplicate controlled_joints"):
        DifferentiationCfg(mode="dynamics", controlled_joints=("j1", "j1"))
    with pytest.raises(TypeError, match="sequence of joint names"):
        DifferentiationCfg(mode="dynamics", controlled_joints=("",))

    # 2. Build a real minimal MuJoCo model with 2 joints, 2 position actuators + 2 velocity dampers.
    xml = """
    <mujoco model="view_test">
      <compiler angle="radian"/>
      <worldbody>
        <body name="base" pos="0 0 0.5">
          <freejoint name="root_free"/>
          <geom type="box" size="0.1 0.1 0.1" mass="1.5"/>
          <body name="link_a" pos="0.2 0 0">
            <joint name="robot_j1" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
            <geom type="capsule" size="0.02 0.1" mass="0.5"/>
          </body>
          <body name="link_b" pos="-0.2 0 0">
            <joint name="robot_j2" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
            <geom type="capsule" size="0.02 0.1" mass="0.4"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <general name="pos_j1" joint="robot_j1" gainprm="50" biasprm="0 -50 0" ctrllimited="true" ctrlrange="-1.2 1.2"/>
        <general name="vel_j1" joint="robot_j1" gainprm="5" biasprm="0 0 -5"/>
        <general name="pos_j2" joint="robot_j2" gainprm="80" biasprm="0 -80 0"/>
        <general name="vel_j2" joint="robot_j2" gainprm="8" biasprm="0 0 -8"/>
      </actuator>
    </mujoco>
    """
    mj_model = mujoco.MjModel.from_xml_string(xml)
    num_envs = 2

    class _FakeArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def numpy(self) -> np.ndarray:
            return self._arr

    # 3 bodies per world in Newton order (worldbody=0 excluded -> base=0, link_a=1, link_b=2).
    raw_map = np.array([[-1, 0, 1, 2], [-1, 3, 4, 5]], dtype=np.int32)
    fake_inner = types.SimpleNamespace(
        model=types.SimpleNamespace(body_count=num_envs * 3),
        mjc_body_to_newton=_FakeArray(raw_map),
        mjw_data=types.SimpleNamespace(
            mocap_pos=_FakeArray(np.zeros((num_envs, 0, 3), dtype=np.float32))
        ),
    )
    fake_adjoint = types.SimpleNamespace(_model=mj_model, _inner=fake_inner)
    fake_service = types.SimpleNamespace(
        adjoint=fake_adjoint,
        device=torch.device("cpu"),
        param_spec=types.SimpleNamespace(
            actuator_names=("pos_j1", "vel_j1", "pos_j2", "vel_j2")
        ),
    )

    view = DifferentiableDynamicsView(
        fake_service, num_envs, controlled_joints=("j2", "j1")
    )
    assert (view.nq, view.nv, view.nu, view.num_movable_bodies) == (
        mj_model.nq,
        mj_model.nv,
        4,
        3,
    )
    assert view.bodies_per_world == 3
    # Suffix resolution ("j1" -> "robot_j1", "j2" -> "robot_j2").
    assert view.position_actuator_indices(("j2", "j1")) == (2, 0)
    assert view.joint_position_stiffness("j1") == pytest.approx(50.0)
    assert view.joint_position_stiffness("j2") == pytest.approx(80.0)
    lo, hi = view.position_actuator_limits(("j1", "j2"))
    # j1 is ctrl-limited [-1.2, 1.2], j2 falls back to jnt_range [-2.0, 2.0].
    torch.testing.assert_close(lo, torch.tensor([-1.2, -2.0]))
    torch.testing.assert_close(hi, torch.tensor([1.2, 2.0]))
    q_adr, d_adr, local_b = view.free_joint_addresses("base")
    assert (q_adr, d_adr, local_b) == (0, 0, 0)
    assert view.body_mass("base") == pytest.approx(1.5)
    assert view.body_wrench_slot("link_a") == 1
    torch.testing.assert_close(view.world_origins(), torch.zeros((num_envs, 3)))

    # Differentiable body_poses and body_wrench_tensor preserve gradients.
    body_q = torch.zeros((num_envs * 3, 7), requires_grad=True)
    fake_state = types.SimpleNamespace(
        physical={"body_q": body_q},
        history={"mujoco_state": torch.zeros((num_envs, mj_model.nq + mj_model.nv))},
    )
    pos, quat = view.body_poses(
        fake_state, ("link_a", "link_b"), origin=torch.ones((num_envs, 3))
    )
    assert pos.shape == (num_envs, 2, 3) and quat.shape == (num_envs, 2, 4)
    pos.sum().backward()
    assert body_q.grad is not None and body_q.grad.abs().sum() > 0

    w = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]] * num_envs, requires_grad=True)
    packed = view.body_wrench_tensor("link_a", w)
    assert packed.shape == (num_envs, 3, 6)
    torch.testing.assert_close(packed[:, 1], w)
    torch.testing.assert_close(packed[:, 0], torch.zeros_like(w))
    packed.sum().backward()
    torch.testing.assert_close(w.grad, torch.ones_like(w))

    # 3. _SceneTransition scatter-writes controlled_joints into native target tensor,
    #    zeroes velocity-damping slots, and keeps gradients intact.
    captured_targets: list[torch.Tensor] = []

    def _fake_step(state, control, *, parameters=None, dt=0.01, publish=False):
        del parameters, dt, publish
        captured_targets.append(control["target"])
        return state

    transition = _SceneTransition.__new__(_SceneTransition)
    transition.mode = "dynamics"
    transition.scene = types.SimpleNamespace(functional_step=_fake_step)
    transition.service = fake_service
    transition.binding = None
    transition._dynamics_view = view
    transition._controlled_joints = ("j2", "j1")
    transition._controlled_slot_to_col = {2: 0, 0: 1}
    transition._controlled_num_joints = 2
    transition._num_actuators = 4
    transition._target_indices = None
    transition._compute_impulse = False
    transition.intervals = 1
    transition.dt = 0.01
    transition.check_current = lambda: None

    action_targets = torch.tensor([[0.7, -0.3], [0.2, 0.9]], requires_grad=True)
    transition.advance(fake_state, {"target": action_targets})
    assert len(captured_targets) == 1
    native = captured_targets[0]
    assert native.shape == (num_envs, 4)
    # Slot 0 <- j1 (col 1), slot 1 <- 0 (vel damper), slot 2 <- j2 (col 0), slot 3 <- 0.
    torch.testing.assert_close(native[:, 0], action_targets[:, 1])
    torch.testing.assert_close(native[:, 1], torch.zeros(num_envs))
    torch.testing.assert_close(native[:, 2], action_targets[:, 0])
    torch.testing.assert_close(native[:, 3], torch.zeros(num_envs))
    (native * torch.tensor([1.0, 5.0, 3.0, 7.0])).sum().backward()
    torch.testing.assert_close(
        action_targets.grad, torch.tensor([[3.0, 1.0], [3.0, 1.0]])
    )

    with pytest.raises(ValueError, match="controlled_joints columns"):
        transition.advance(fake_state, {"target": torch.zeros((num_envs, 3))})

    # 4. env.dynamics_view exposes the view in managed dynamics mode and rejects other modes.
    env = DifferentiableEnv.__new__(DifferentiableEnv)
    env._managed = True
    env._closed = False
    env._executor = transition
    env.cfg = types.SimpleNamespace(differentiation=cfg)
    assert env.dynamics_view is view
    env.cfg = types.SimpleNamespace(
        differentiation=DifferentiationCfg(mode="kinematics")
    )
    with pytest.raises(RuntimeError, match="managed dynamics mode"):
        _ = env.dynamics_view


if __name__ == "__main__":
    if sys.argv[1] == "ndm":
        _exercise_nerd(Path.cwd())
    else:
        _exercise(sys.argv[1])
    print("transition checks passed")
