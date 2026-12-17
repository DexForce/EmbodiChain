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

"""CPU-safe validation for DiffMuJoCo RL benchmark registry and SHAC/PPO YAML configs."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml

from embodichain.learning.models import build_mlp_from_cfg
from embodichain.learning.rl.algo import build_algo
from embodichain.learning.rl.bptt import build_bptt_strategy
from embodichain.learning.rl.env import get_registered_learning_env_names
from embodichain.learning.rl.policies import build_policy
from embodichain.learning.rl.train import _differentiable_config

from examples.learning.diff_mujoco_rl import (
    ALL_REGISTERED_ENV_NAMES,
    register_all_envs,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_ROOT = _REPO_ROOT / "examples" / "learning" / "diff_mujoco_rl" / "configs"

_EXPECTED_TASK_DIRS = (
    "push_cube",
    "air_hover",
    "cart_pole",
    "ur10_push",
    "ant",
    "quad_hover",
    "lab_openarm",
    "lab_franka",
    "lab_arl",
    "lab_humanoid",
    "lab_ant",
    "lab_cartpole_showcase",
    "lab_pendulum",
    "lab_cartpole",
    "s1_bimanual_flip",
    "s2_dex_inhand_cube",
    "s3_arm_peg_insert",
    "s4_quadruped_track",
    "s5_force_slide",
    "supermimic/box_in_bin",
    "supermimic/lemon",
    "supermimic/square",
    "supermimic/mug_hang",
    "supermimic/drawer",
)


@pytest.mark.no_sim
def test_register_all_envs_and_cg_shac_bptt_strategy() -> None:
    registered = register_all_envs()
    env_names = set(get_registered_learning_env_names())
    for name in ALL_REGISTERED_ENV_NAMES:
        assert name in registered
        assert name.lower() in env_names
    strategy = build_bptt_strategy("cuda_graph_shac", warmup_steps=2)
    assert strategy.canonical_mode == "cuda_graph_shac"
    alias_strategy = build_bptt_strategy("cg_shac")
    assert alias_strategy.canonical_mode == "cuda_graph_shac"


@pytest.mark.no_sim
def test_every_task_has_paired_differentiable_and_ppo_configs() -> None:
    for rel_dir in _EXPECTED_TASK_DIRS:
        task_dir = _CONFIG_ROOT / rel_dir
        assert (
            task_dir / "cg_shac.yaml"
        ).is_file(), f"Missing cg_shac.yaml in {rel_dir}"
        assert (task_dir / "ppo.yaml").is_file(), f"Missing ppo.yaml in {rel_dir}"


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "config_path",
    sorted(_CONFIG_ROOT.rglob("*.yaml")),
    ids=lambda p: p.relative_to(_CONFIG_ROOT).as_posix(),
)
def test_diff_mujoco_rl_yaml_config_builds_policy_algo_and_trainer_cfg(
    config_path: Path, tmp_path: Path
) -> None:
    register_all_envs()
    cfg_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert isinstance(cfg_data, dict)
    for section in ("trainer", "policy", "algorithm"):
        assert section in cfg_data, f"{config_path} missing {section!r}"

    trainer_cfg = cfg_data["trainer"]
    env_name = trainer_cfg["learning_env"]["name"]
    assert env_name.lower() in get_registered_learning_env_names()

    obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(32,), dtype=np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)
    device = torch.device("cpu")

    actor = None
    if cfg_data["policy"]["name"] == "actor_only":
        actor = build_mlp_from_cfg(
            cfg_data["policy"]["actor"], obs_space.shape[0], act_space.shape[0]
        )
    policy = build_policy(cfg_data["policy"], obs_space, act_space, device, actor=actor)
    algo_name = cfg_data["algorithm"]["name"]
    algo = build_algo(algo_name, dict(cfg_data["algorithm"]["cfg"]), policy, device)
    assert algo is not None

    if algo_name in {"apg_actor_critic", "apg"}:
        diff_cfg = _differentiable_config(
            trainer_cfg,
            seed=int(trainer_cfg.get("seed", 0)),
            checkpoint_dir=tmp_path,
            exp_name=str(trainer_cfg["exp_name"]),
            eval_freq=int(trainer_cfg.get("eval_freq", 0)),
            eval_seed=int(trainer_cfg.get("eval_seed", 777)),
            use_wandb=False,
        )
        strategy = build_bptt_strategy(
            diff_cfg.rollout_mode, **(diff_cfg.bptt_options or {})
        )
        strategy.validate_config(
            diff_cfg, diff_cfg.update_horizon or diff_cfg.segment_length
        )
    else:
        assert algo_name == "ppo"
        assert int(trainer_cfg["buffer_size"]) > 0
        # The Isaac Lab ports keep the upstream PPO hyperparameters, which may
        # leave observations unnormalized.
        if not str(trainer_cfg["exp_name"]).startswith("lab_"):
            assert cfg_data["policy"]["actor_obs_normalization"] is True
            assert cfg_data["policy"]["critic_obs_normalization"] is True
