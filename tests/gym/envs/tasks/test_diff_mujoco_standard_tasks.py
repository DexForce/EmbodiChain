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

"""Contract and GPU verification tests for standard differentiable MuJoCo RL tasks."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from embodichain.extensions.benchmarks.model_based_rl.tasks import register_tasks
from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
from embodichain.lab.gym.utils.registration import (
    build_env,
    discover_task_packages,
    execute_init_hooks,
    get_env_spec,
)
from embodichain.learning.rl import (
    AdversarialDRCfg,
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
    build_bptt_strategy,
    normalize_rollout_mode,
)
from embodichain.learning.rl.algo import build_algo, get_registered_algo_names
from embodichain.learning.rl.policies import build_policy
from embodichain.learning.rl.utils.trainer import Trainer
from embodichain.utils.config_paths import resolve_config_path

TASKS_ROOT = (
    Path(__file__).resolve().parents[4]
    / "extensions"
    / "src"
    / "embodichain"
    / "extensions"
    / "tasks"
    / "configs"
    / "tasks"
)
BENCHMARK_TASKS_ROOT = (
    Path(__file__).resolve().parents[4]
    / "extensions"
    / "src"
    / "embodichain"
    / "extensions"
    / "benchmarks"
    / "model_based_rl"
    / "tasks"
    / "configs"
)

TASK_CONFIGS = (
    (
        "ForceSlide-v1",
        TASKS_ROOT / "manipulation" / "force_slide",
        ("shac", "ahac", "ppo", "grad_advdr"),
        True,
    ),
    (
        "DiffQuadrupedTrack-v1",
        TASKS_ROOT / "locomotion" / "velocity" / "diff_quadruped",
        ("shac", "ahac", "ppo"),
        True,
    ),
    (
        "DiffPegInsert-v1",
        BENCHMARK_TASKS_ROOT / "assembly" / "diff_peg_insert",
        ("shac", "ahac", "ppo"),
        False,
    ),
    (
        "DiffDexInHandCube-v1",
        BENCHMARK_TASKS_ROOT / "free_object_manipulation" / "diff_inhand_cube",
        ("shac", "ahac", "ppo"),
        False,
    ),
    (
        "DiffBimanualFlip-v1",
        BENCHMARK_TASKS_ROOT / "free_object_manipulation" / "diff_bimanual_flip",
        ("shac", "ahac", "ppo"),
        False,
    ),
    (
        "DiffCartPole-v1",
        BENCHMARK_TASKS_ROOT / "balance_flight" / "diff_cartpole",
        ("shac", "ahac", "ppo"),
        False,
    ),
    (
        "DiffOpenArmDrawer-v1",
        BENCHMARK_TASKS_ROOT / "articulated_manipulation" / "diff_openarm_drawer",
        ("shac", "ahac", "ppo"),
        False,
    ),
)


@pytest.mark.parametrize(
    ("env_id", "task_dir", "expected_agents", "has_catalog"), TASK_CONFIGS
)
def test_standard_diff_mujoco_task_configs_and_agents_validate(
    env_id: str,
    task_dir: Path,
    expected_agents: tuple[str, ...],
    has_catalog: bool,
) -> None:
    """Verify registration, strict Gym decoding, and paired train-rl agent configs."""
    discover_task_packages()
    execute_init_hooks()
    register_tasks()

    spec = get_env_spec(env_id)
    assert spec.supports_rl is True

    env_yaml = task_dir / "env.yaml"
    if has_catalog:
        catalog = yaml.safe_load((task_dir / "catalog.yaml").read_text())
        assert (
            catalog["deployments"][catalog["default_deployment"]]["config"]
            == "env.yaml"
        )
    else:
        assert not (task_dir / "catalog.yaml").exists()

    raw_env = yaml.safe_load(env_yaml.read_text())
    env_cfg = config_to_cfg(
        raw_env, manager_modules=get_manager_modules(), source_path=env_yaml
    )
    assert env_cfg.differentiation is not None
    assert env_cfg.differentiation.mode == "dynamics"
    env_cfg.differentiation.validate()

    registered_algos = set(get_registered_algo_names())
    for agent_name in expected_agents:
        agent_path = task_dir / "agents" / f"{agent_name}.yaml"
        assert agent_path.is_file(), f"Missing agent config {agent_path}"
        cfg = yaml.safe_load(agent_path.read_text())
        resolved_gym = resolve_config_path(
            cfg["trainer"]["gym_config"], base_dir=agent_path.parent
        ).resolve()
        assert resolved_gym == env_yaml.resolve()
        algo_name = cfg["algorithm"]["name"].lower()
        assert algo_name in registered_algos
        if "rollout_mode" in cfg["trainer"]:
            mode = normalize_rollout_mode(cfg["trainer"]["rollout_mode"])
            use_cuda_graph = bool(cfg["trainer"].get("use_cuda_graph", False))
            bptt_opts = dict(cfg["trainer"].get("bptt_options") or {})
            strategy_opts = dict(bptt_opts)
            if use_cuda_graph:
                strategy_opts["use_cuda_graph"] = True
            strategy = build_bptt_strategy(mode, **strategy_opts)
            adv = cfg["trainer"].get("adversarial_dr")
            diff_cfg = DifferentiableTrainerCfg(
                rollout_mode=mode,
                use_cuda_graph=use_cuda_graph,
                segment_length=int(cfg["trainer"]["segment_length"]),
                update_horizon=int(cfg["trainer"]["update_horizon"]),
                adversarial_dr=AdversarialDRCfg(**adv) if adv else None,
                bptt_options=bptt_opts or None,
            )
            strategy.validate_config(diff_cfg, diff_cfg.update_horizon)
            if agent_name == "shac":
                assert use_cuda_graph is True
            if adv and adv.get("enabled", True):
                assert len(env_cfg.differentiation.params) > 0


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
@pytest.mark.parametrize(
    ("env_id", "task_dir", "_agents", "_has_catalog"), TASK_CONFIGS
)
def test_standard_diff_mujoco_task_fd_parity_and_ppo_gpu(
    env_id: str,
    task_dir: Path,
    _agents: tuple[str, ...],
    _has_catalog: bool,
    tmp_path: Path,
) -> None:
    """Run GPU FD/CG-SHAC/PPO checks in a fresh process so NoRender never clashes with a shard's native renderer."""
    del _agents, _has_catalog
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            env_id,
            str(task_dir),
            str(tmp_path),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
    )
    assert (
        result.returncode == 0
        and "standard diff mujoco gpu checks passed" in result.stdout
    ), (result.stdout + result.stderr)


def _exercise_standard_diff_mujoco_task_gpu(
    env_id: str,
    task_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify multi-step FD gradients, CG-SHAC vs eager SHAC parity, and PPO rollout on GPU."""

    discover_task_packages()
    execute_init_hooks()
    register_tasks()

    env_yaml = task_dir / "env.yaml"
    raw_env = yaml.safe_load(env_yaml.read_text())
    raw_env["num_envs"] = 8
    env_cfg = config_to_cfg(
        raw_env, manager_modules=get_manager_modules(), source_path=env_yaml
    )
    env = build_env(env_id, base_env_cfg=env_cfg)
    try:
        device = torch.device(env.device)

        # 1. Multi-step central FD directional gradient check along gradient direction.
        env.reset(seed=11)
        snap_t, snap_m = env.capture_checkpoint_state()
        act_dim = env.single_action_space.shape[-1]
        actions = torch.zeros((6, 8, act_dim), device=device, requires_grad=True)
        with torch.no_grad():
            actions.uniform_(-0.25, 0.25)
            if env_id == "ForceSlide-v1":
                actions[:, :, 2] = -0.3
        total_r = torch.zeros(8, device=device)
        for t in range(6):
            _, rew, _, _, _ = env.step(actions[t])
            total_r = total_r + rew
        total_r.mean().backward()
        grad_ana = actions.grad.detach().clone()
        direction = grad_ana / grad_ana.norm().clamp_min(1.0e-8)

        eps = 1.0e-3

        def _eval_at(delta: float) -> float:
            with torch.no_grad():
                env.restore_checkpoint_state(tuple(t.clone() for t in snap_t), snap_m)
                acc = torch.zeros(8, device=device)
                for t in range(6):
                    _, rew, _, _, _ = env.step(
                        actions.detach()[t] + delta * direction[t]
                    )
                    acc = acc + rew
                return float(acc.mean().item())

        fd = (_eval_at(eps) - _eval_at(-eps)) / (2.0 * eps)
        ana = float((grad_ana * direction).sum().item())
        assert abs(ana - fd) / max(abs(fd), 1.0e-6) < 1.0e-2

        # 1b. Action-bound clamping invariance: out-of-range PPO samples (+/-2.0)
        # must map identically to the declared [-1, 1] box boundary.
        with torch.no_grad():
            env.restore_checkpoint_state(tuple(t.clone() for t in snap_t), snap_m)
            obs_one, rew_one, _, _, _ = env.step(
                torch.ones((8, act_dim), device=device)
            )
            env.restore_checkpoint_state(tuple(t.clone() for t in snap_t), snap_m)
            obs_two, rew_two, _, _, _ = env.step(
                torch.full((8, act_dim), 2.0, device=device)
            )
            torch.testing.assert_close(obs_two, obs_one, atol=1.0e-5, rtol=1.0e-5)
            torch.testing.assert_close(rew_two, rew_one, atol=1.0e-5, rtol=1.0e-5)

        # 1c. DiffOpenArmDrawer-v1 must score a drawer held at its 0.30 m stop as success.
        if env_id == "DiffOpenArmDrawer-v1":
            with torch.no_grad():
                view = env.dynamics_view
                st_open = view.empty_mujoco_state()
                st_open[:, env._arm_qadr] = env._home
                st_open[:, env._drawer_qadr] = env.DRAWER_TRAVEL
                func_open = env._functional_state_from_mujoco(st_open)
                _, _, _, _, open_info = env._evaluate_transition(
                    func_open,
                    torch.zeros((8, act_dim), device=device),
                    func_open,
                    {"prev_action": torch.zeros((8, act_dim), device=device)},
                )
                assert bool(open_info["success"].all().item())

        # 1d. DiffBimanualFlip-v1 must require both upright flip AND +y outfeed inside bounds.
        if env_id == "DiffBimanualFlip-v1":
            with torch.no_grad():
                view = env.dynamics_view
                zero_act = torch.zeros((8, act_dim), device=device)
                task_mem = {"prev_action": zero_act}
                pq = env._parcel_qadr
                # Upright at start (parcel_y == 0) must NOT count as delivered success.
                st_start = view.empty_mujoco_state(use_qpos0=True)
                st_start[:, pq : pq + 3] = (
                    torch.tensor([env.PARCEL_NOMINAL_X, 0.0, 0.05], device=device)
                    + env._world_offsets
                )
                st_start[:, pq + 3 : pq + 7] = torch.tensor(
                    [1.0, 0.0, 0.0, 0.0], device=device
                )
                f_start = env._functional_state_from_mujoco(st_start)
                _, term_s, _, _, info_s = env._evaluate_transition(
                    f_start, zero_act, f_start, task_mem
                )
                assert not bool(term_s.any().item())
                assert bool((info_s["flipped"] > 0.5).all().item())
                assert not bool(info_s["success"].any().item())

                # Upright out-of-bounds (terminated) must NOT count as success.
                st_oob = st_start.clone()
                st_oob[:, pq] = env.PARCEL_NOMINAL_X + 0.55 + env._world_offsets[:, 0]
                st_oob[:, pq + 1] = env.OUTFEED_TARGET_Y + env._world_offsets[:, 1]
                f_oob = env._functional_state_from_mujoco(st_oob)
                _, term_oob, _, _, info_oob = env._evaluate_transition(
                    f_oob, zero_act, f_oob, task_mem
                )
                assert bool(term_oob.all().item())
                assert not bool(info_oob["success"].any().item())

                # Upright at OUTFEED_TARGET_Y inside bounds MUST count as success.
                st_done = st_start.clone()
                st_done[:, pq + 1] = env.OUTFEED_TARGET_Y + env._world_offsets[:, 1]
                f_done = env._functional_state_from_mujoco(st_done)
                _, term_d, _, _, info_d = env._evaluate_transition(
                    f_done, zero_act, f_done, task_mem
                )
                assert not bool(term_d.any().item())
                assert bool(info_d["success"].all().item())

        # 1e. End-to-end checkpoint evaluation + RunningObservationNormalizer +
        #     mass/friction sweep + trace capture on DiffCartPole-v1.
        if env_id == "DiffCartPole-v1":
            from embodichain.extensions.benchmarks.model_based_rl.evaluators.task_eval import (
                _perturbed_mass_friction,
                evaluate_policy_checkpoint,
            )
            from embodichain.extensions.benchmarks.model_based_rl.registry import (
                load_task_registry,
            )

            # Verify _perturbed_mass_friction mutates dynamics and restores bit-for-bit.
            with torch.no_grad():
                env.restore_checkpoint_state(tuple(t.clone() for t in snap_t), snap_m)
                probe_act = torch.full((8, act_dim), 0.5, device=device)
                obs_nom, _, _, _, _ = env.step(probe_act)
                with _perturbed_mass_friction(
                    env, mass_scale=1.5, friction_scale=0.5
                ) as applied:
                    assert applied is True
                    env.restore_checkpoint_state(
                        tuple(t.clone() for t in snap_t), snap_m
                    )
                    obs_pert, _, _, _, _ = env.step(probe_act)
                    assert float((obs_pert - obs_nom).abs().max().item()) > 1.0e-4
                env.restore_checkpoint_state(tuple(t.clone() for t in snap_t), snap_m)
                obs_restored, _, _, _, _ = env.step(probe_act)
                torch.testing.assert_close(
                    obs_restored, obs_nom, atol=1.0e-6, rtol=1.0e-6
                )

            # Save a real DifferentiableTrainer checkpoint with RunningObservationNormalizer
            # and evaluate it through evaluate_policy_checkpoint.
            shac_yaml = task_dir / "agents" / "shac.yaml"
            shac_cfg = yaml.safe_load(shac_yaml.read_text(encoding="utf-8"))
            ckpt_pol = build_policy(
                copy.deepcopy(shac_cfg["policy"]),
                int(env.single_observation_space.shape[0]),
                env.single_action_space,
                device,
            )
            ckpt_algo = build_algo(
                "apg_actor_critic",
                {
                    "optimizer": {"name": "adam", "learning_rate": 1.0e-3},
                    "critic_optimizer": {"name": "adam", "learning_rate": 2.0e-3},
                    "gamma": 0.99,
                    "gae_lambda": 0.95,
                    "critic_epochs": 1,
                    "critic_minibatches": 2,
                    "normalize_return": True,
                },
                ckpt_pol,
                device,
            )
            ckpt_trainer = DifferentiableTrainer(
                DifferentiableTrainerCfg(
                    rollout_mode="segmented",
                    use_cuda_graph=False,
                    segment_length=4,
                    update_horizon=4,
                    clip_actions_to_space=True,
                    normalize_observations=True,
                    checkpoint_dir=str(tmp_path / "ckpts"),
                    experiment_name="cartpole_eval_smoke",
                    rollout_seed=7,
                ),
                env,
                ckpt_pol,
                ckpt_algo,
            )
            ckpt_trainer.collector.reset(seed=7)
            ckpt_trainer.update_once()
            ckpt_path = Path(ckpt_trainer.save_checkpoint())

            eval_out = evaluate_policy_checkpoint(
                task=load_task_registry()["diff_cartpole"],
                task_config_dir=task_dir,
                agent_yaml=shac_yaml,
                checkpoint_path=ckpt_path,
                device=str(device),
                num_episodes=4,
                num_eval_envs=4,
                eval_seed=777,
                eval_mass_friction=True,
                save_traces=True,
            )
            assert "eval/success_rate" in eval_out["nominal"]
            assert "angle" in eval_out["specialist_metrics"]
            assert len(eval_out["traces"]) == 4
            assert len(eval_out["traces"][0]) >= 1
            assert "success" in eval_out["traces"][0][-1]
            assert eval_out["robustness"]["status"] == "completed"
            assert len(eval_out["robustness"]["regimes"]) == 7

        # 2. Exact CG-SHAC vs eager SHAC parity from identical reset state.
        torch.manual_seed(123)
        base_policy = build_policy(
            {
                "name": "actor_critic",
                "actor": {
                    "type": "mlp",
                    "network_cfg": {"hidden_sizes": [32, 32], "activation": "elu"},
                },
                "critic": {
                    "type": "mlp",
                    "network_cfg": {"hidden_sizes": [32, 32], "activation": "elu"},
                },
            },
            env.single_observation_space,
            env.single_action_space,
            device,
        )

        def _run_update(*, use_cuda_graph: bool):
            pol = copy.deepcopy(base_policy)
            algo = build_algo(
                "apg_actor_critic",
                {
                    "optimizer": {"name": "adam", "learning_rate": 1.0e-3},
                    "critic_optimizer": {"name": "adam", "learning_rate": 2.0e-3},
                    "gamma": 0.99,
                    "gae_lambda": 0.95,
                    "critic_epochs": 2,
                    "critic_minibatches": 2,
                    "normalize_return": True,
                },
                pol,
                device,
            )
            trainer = DifferentiableTrainer(
                DifferentiableTrainerCfg(
                    rollout_mode="segmented",
                    use_cuda_graph=use_cuda_graph,
                    segment_length=6,
                    update_horizon=6,
                    deterministic_actions=True,
                    clip_actions_to_space=True,
                    normalize_observations=True,
                    rollout_seed=42,
                ),
                env,
                pol,
                algo,
            )
            trainer.collector.reset(seed=42)
            metrics = trainer.update_once()
            actor_vec = torch.cat(
                [p.detach().flatten() for p in pol.actor.parameters()]
            )
            return metrics, actor_vec

        m_eager, w_eager = _run_update(use_cuda_graph=False)
        m_cg, w_cg = _run_update(use_cuda_graph=True)
        assert m_cg["cuda_graph_replayed"] == 1.0
        assert abs(m_eager["loss"] - m_cg["loss"]) < 1.0e-4
        assert abs(m_eager["grad_norm"] - m_cg["grad_norm"]) < 1.0e-4
        assert float((w_eager - w_cg).abs().max().item()) < 1.0e-4

        # 3. Standard PPO Trainer runs cleanly on the same managed DifferentiableEnv.
        ppo_pol = copy.deepcopy(base_policy)
        ppo_algo = build_algo(
            "ppo",
            {
                "optimizer": {"name": "adam", "learning_rate": 3.0e-4},
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "n_epochs": 2,
                "num_mini_batches": 2,
                "batch_size": 32,
            },
            ppo_pol,
            device,
        )
        ppo_trainer = Trainer(
            policy=ppo_pol,
            env=env,
            algorithm=ppo_algo,
            buffer_size=8,
            writer=None,
            eval_freq=0,
            save_freq=0,
            checkpoint_dir=str(tmp_path),
            exp_name=f"test_ppo_{env_id}",
            use_wandb=False,
        )
        ppo_trainer.train(total_timesteps=64)
        assert ppo_trainer.num_updates >= 1
    finally:
        env.close()


if __name__ == "__main__":
    _exercise_standard_diff_mujoco_task_gpu(
        sys.argv[1],
        Path(sys.argv[2]),
        Path(sys.argv[3]),
    )
    print("standard diff mujoco gpu checks passed")
