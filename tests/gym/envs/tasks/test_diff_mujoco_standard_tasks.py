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
import math
import inspect
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import subprocess
import sys

import pytest
import torch
import yaml

from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
from embodichain.lab.gym.utils.registration import (
    build_env,
    discover_task_packages,
    execute_init_hooks,
    get_env_spec,
)
from embodichain.learning.rl import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
    build_bptt_strategy,
    normalize_rollout_mode,
)
from embodichain.learning.rl.algo import build_algo, get_registered_algo_names
from embodichain.learning.rl.policies import build_policy
from embodichain.learning.rl.train import _differentiable_config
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

TASK_CONFIGS = (
    (
        "ForceSlide-v1",
        TASKS_ROOT / "manipulation" / "force_slide",
        ("shac", "ahac", "ppo", "grad_advdr"),
    ),
    (
        "DiffQuadrupedTrack-v1",
        TASKS_ROOT / "locomotion" / "velocity" / "diff_quadruped",
        ("shac", "ahac", "ppo"),
    ),
    (
        "DiffPegInsert-v1",
        TASKS_ROOT / "manipulation" / "diff_peg_insert",
        ("shac", "ahac", "ppo"),
    ),
    (
        "DiffDexInHandCube-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_inhand_cube",
        ("shac", "ahac", "ppo"),
    ),
    (
        "DiffBimanualFlip-v1",
        TASKS_ROOT / "manipulation" / "diff_bimanual_flip",
        ("shac", "ahac", "ppo"),
    ),
    (
        "DiffCartPole-v1",
        TASKS_ROOT / "classic_control" / "diff_cartpole",
        ("shac", "shac_eager", "ahac", "ppo", "apg"),
    ),
    (
        "DiffOpenArmDrawer-v1",
        TASKS_ROOT / "manipulation" / "diff_openarm_drawer",
        ("shac", "ahac", "ppo"),
    ),
    (
        "DiffCartPoleShowcase-v1",
        TASKS_ROOT / "classic_control" / "diff_cartpole_showcase",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffCartPoleCamera-v1",
        TASKS_ROOT / "classic_control" / "diff_cartpole_camera",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffOpenArmDrawer-v1",
        TASKS_ROOT / "manipulation" / "diff_openarm_drawer",
        ("shac.clamp", "shac_eager.clamp", "ppo.clamp", "apg.clamp"),
        "env.clamp.yaml",
    ),
    (
        "DiffOpenArmDrawer-v1",
        TASKS_ROOT / "manipulation" / "diff_openarm_drawer",
        ("ppo.facing",),
        "env.facing.yaml",
    ),
    (
        "DiffFrankaDrawer-v1",
        TASKS_ROOT / "manipulation" / "diff_franka_drawer",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffFrankaDrawer-v1",
        TASKS_ROOT / "manipulation" / "diff_franka_drawer",
        ("ppo.touch",),
        "env.touch.yaml",
    ),
    (
        "DiffSo101Keyboard-v1",
        TASKS_ROOT / "manipulation" / "diff_so101_keyboard",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffAllegroReorient-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_allegro_reorient",
        ("shac", "shac_eager", "ppo", "ppo.capped", "apg"),
    ),
    (
        "DiffShadowReorient-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_shadow_reorient",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffShadowHandover-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_shadow_handover",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffShadowReorientCamera-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_shadow_reorient_camera",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffShadowReorientCamera-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_shadow_reorient_camera",
        (),
        "env.play.yaml",
    ),
    (
        "DiffKukaAllegroLift-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_kuka_allegro_lift",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffKukaAllegroReorient-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_kuka_allegro_reorient",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffKukaAllegroLiftCamera-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_kuka_allegro_lift_camera",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffKukaAllegroReorientCamera-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_kuka_allegro_reorient_camera",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffShadowReorientCamera-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_shadow_reorient_camera",
        ("shac_eager.camera", "ppo.camera", "apg.camera"),
        "env.camera.yaml",
    ),
    (
        "DiffKukaAllegroLiftCamera-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_kuka_allegro_lift_camera",
        ("shac_eager.camera", "ppo.camera", "apg.camera"),
        "env.camera.yaml",
    ),
    (
        "DiffKukaAllegroReorientCamera-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_kuka_allegro_reorient_camera",
        ("shac_eager.camera", "ppo.camera", "apg.camera"),
        "env.camera.yaml",
    ),
    (
        "DiffCartDoublePendulum-v1",
        TASKS_ROOT / "classic_control" / "diff_double_pendulum",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffCartDoublePendulum-v1",
        TASKS_ROOT / "classic_control" / "diff_double_pendulum",
        ("apg.bound_charge",),
        "env.bound_charge.yaml",
    ),
    (
        "DiffFourbarPole-v1",
        TASKS_ROOT / "classic_control" / "diff_fourbar_pole",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffArlHover-v1",
        TASKS_ROOT / "classic_control" / "diff_arl_hover",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffCartPoleCamera-v1",
        TASKS_ROOT / "classic_control" / "diff_cartpole_camera",
        ("shac_eager.centering",),
        "env.centering.yaml",
    ),
    (
        "DiffCartPoleCamera-v1",
        TASKS_ROOT / "classic_control" / "diff_cartpole_camera",
        ("shac_eager.camera", "ppo.camera", "apg.camera"),
        "env.camera.yaml",
    ),
    (
        "DiffArlNav-v1",
        TASKS_ROOT / "classic_control" / "diff_arl_nav",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffAnt-v1",
        TASKS_ROOT / "locomotion" / "diff_ant",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
    (
        "DiffHumanoid-v1",
        TASKS_ROOT / "locomotion" / "diff_humanoid",
        ("shac", "shac_eager", "ppo", "apg"),
    ),
)

# Deployments that train PPO on the reward of the Isaac Lab task.
_ISAACLAB_REWARD_ENV = "env.isaaclab_reward.yaml"
_ISAACLAB_REWARD_TASKS = (
    ("DiffCartPole-v1", TASKS_ROOT / "classic_control" / "diff_cartpole"),
    (
        "DiffCartPoleShowcase-v1",
        TASKS_ROOT / "classic_control" / "diff_cartpole_showcase",
    ),
    (
        "DiffCartDoublePendulum-v1",
        TASKS_ROOT / "classic_control" / "diff_double_pendulum",
    ),
    ("DiffAnt-v1", TASKS_ROOT / "locomotion" / "diff_ant"),
    ("DiffHumanoid-v1", TASKS_ROOT / "locomotion" / "diff_humanoid"),
    ("DiffOpenArmDrawer-v1", TASKS_ROOT / "manipulation" / "diff_openarm_drawer"),
    ("DiffFrankaDrawer-v1", TASKS_ROOT / "manipulation" / "diff_franka_drawer"),
    ("DiffSo101Keyboard-v1", TASKS_ROOT / "manipulation" / "diff_so101_keyboard"),
    (
        "DiffAllegroReorient-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_allegro_reorient",
    ),
    (
        "DiffShadowReorient-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_shadow_reorient",
    ),
    (
        "DiffKukaAllegroLift-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_kuka_allegro_lift",
    ),
    (
        "DiffKukaAllegroReorient-v1",
        TASKS_ROOT / "manipulation" / "dexterous" / "diff_kuka_allegro_reorient",
    ),
)
# Tasks whose two rewards coincide until a hard event of the Isaac Lab reward
# occurs, which a short random rollout does not reach.
_ISAACLAB_REWARD_EVENT_ONLY = frozenset(
    {
        "DiffShadowReorient-v1",
        "DiffKukaAllegroLift-v1",
        "DiffKukaAllegroReorient-v1",
    }
)

# An entry may name the deployment config it checks; the default is env.yaml.
TASK_PARAMS = tuple(
    entry if len(entry) == 4 else (*entry, "env.yaml") for entry in TASK_CONFIGS
) + tuple(
    (env_id, task_dir, ("ppo.isaaclab_reward",), _ISAACLAB_REWARD_ENV)
    for env_id, task_dir in _ISAACLAB_REWARD_TASKS
)

_FIXED_BASE_TASKS = frozenset(
    {
        "DiffPegInsert-v1",
        "DiffDexInHandCube-v1",
        "DiffBimanualFlip-v1",
        "DiffCartPole-v1",
        "DiffCartPoleShowcase-v1",
        "DiffCartPoleCamera-v1",
        "DiffOpenArmDrawer-v1",
        "DiffFrankaDrawer-v1",
        "DiffAllegroReorient-v1",
        "DiffSo101Keyboard-v1",
        "DiffShadowReorient-v1",
        "DiffShadowHandover-v1",
        "DiffShadowReorientCamera-v1",
        "DiffKukaAllegroLift-v1",
        "DiffKukaAllegroReorient-v1",
        "DiffKukaAllegroLiftCamera-v1",
        "DiffKukaAllegroReorientCamera-v1",
        "DiffCartDoublePendulum-v1",
        "DiffFourbarPole-v1",
    }
)
_SKIP_SENTINEL = "standard diff mujoco gpu checks skipped: "

# The cube rests on the fingers of the hand, so contacts switch inside the
# finite-difference step: the reward along the gradient direction is piecewise
# linear with jumps, and a two-point difference is not a reference for it. The
# same switches make two runs of one update differ in single weights.
_CONTACT_SWITCHING_TASKS = frozenset(
    {"DiffAllegroReorient-v1", "DiffShadowHandover-v1"}
)

# The image encoder of this deployment learns during every update, so the eager
# and CUDA-graph updates do not start from the same encoder. The GPU checks run
# on the env.play.yaml deployment of the task, which holds the encoder fixed.
_GPU_CHECKS_ON_OTHER_DEPLOYMENT = frozenset(
    {("DiffShadowReorientCamera-v1", "env.yaml")}
)


# These deployments read the scene cameras, which render outside the update, so
# a CUDA graph of the update cannot be captured: the parity step checks that the
# capture is refused before it starts.
_SCENE_CAMERA_DEPLOYMENTS = frozenset(
    {
        ("DiffCartPoleCamera-v1", "env.camera.yaml"),
        ("DiffShadowReorientCamera-v1", "env.camera.yaml"),
        ("DiffKukaAllegroLiftCamera-v1", "env.camera.yaml"),
        ("DiffKukaAllegroReorientCamera-v1", "env.camera.yaml"),
    }
)


def _dexsim_lacks_static_mocap_adjoint() -> bool:
    """Return True when the installed DexSim pure_mujoco adjoint rejects nmocap > 0."""
    try:
        from dexsim.engine.newton_physics._pure_mujoco_forest_gpu import (
            PureMuJoCoForestGPUAdjoint,
        )

        src = inspect.getsource(PureMuJoCoForestGPUAdjoint._validate_solver)
    except (ImportError, OSError, TypeError):
        return False
    return "mocap_pos" not in src


def test_bound_charge_adds_up_over_a_path_and_keeps_its_gradient() -> None:
    """Verify the step charges of a path depend only on its ends and stay differentiable past the bound."""
    from embodichain.extensions.tasks.utils.smooth_reward import (
        bound_charge,
        soft_bound,
    )

    torch.manual_seed(0)
    # An upper bound and a lower one, as the rail end and the fall height are.
    for nominal, limit in ((0.5, 3.0), (1.3, 0.8)):
        start = torch.full((1, 5), nominal, dtype=torch.float64)
        onto = torch.full((1, 5), limit, dtype=torch.float64)
        detour = nominal + 2.0 * torch.randn(38, 5, dtype=torch.float64)
        for end, charged in ((onto, 1.0), (start, 0.0)):
            path = torch.cat((start, detour, end))
            steps = len(path) - 1
            for discount in (1.0, 0.99):
                total = sum(
                    discount**k
                    * bound_charge(path[k], path[k + 1], nominal, limit, discount)
                    for k in range(steps)
                )
                expected = torch.full_like(total, charged * discount**steps)
                assert torch.allclose(total, expected, atol=1.0e-9)

        beyond = torch.tensor(limit + 0.2 * (limit - nominal), requires_grad=True)
        bound_charge(torch.tensor(nominal), beyond, nominal, limit).backward()
        outward = 1.0 if limit > nominal else -1.0
        assert float(beyond.grad) * outward > 0.0
        clamped = torch.tensor(float(beyond), requires_grad=True)
        soft_bound(clamped, nominal, limit).backward()
        assert float(clamped.grad) == 0.0


def test_drawer_touch_option_pays_the_hold_only_with_both_pads_on_the_handle() -> None:
    """Verify the opening terms lose the chosen share of the hold without contact and the contact has no gradient."""
    from embodichain.extensions.tasks.manipulation._diff_drawer_clamp import (
        ClampDrawerCfg,
        _touch_gated,
    )

    hold = torch.tensor([0.9, 0.9, 0.4], requires_grad=True)
    touching = torch.tensor([True, False, True])
    assert _touch_gated(hold, touching, 0.0) is hold
    assert torch.allclose(_touch_gated(hold, touching, 1.0), hold * touching)
    partly = _touch_gated(hold, touching, 0.25)
    assert torch.allclose(partly, hold * torch.tensor([1.0, 0.75, 1.0]))
    partly.sum().backward()
    assert torch.allclose(hold.grad, torch.tensor([1.0, 0.75, 1.0]))

    assert ClampDrawerCfg.from_dict(None).touch == 0.0
    assert ClampDrawerCfg.from_dict({"touch": 1.0}).touch == 1.0
    with pytest.raises(ValueError, match="touch"):
        ClampDrawerCfg.from_dict({"touch": 1.5})


def test_drawer_align_and_facing_options_are_opt_in_and_checked() -> None:
    """Verify both terms are off by default and a negative alignment weight is refused."""
    from embodichain.extensions.tasks.manipulation._diff_drawer_clamp import (
        ClampDrawerCfg,
    )

    default = ClampDrawerCfg.from_dict(None)
    assert default.align == 0.0 and default.facing is False
    chosen = ClampDrawerCfg.from_dict({"align": 1.0, "facing": True})
    assert chosen.align == 1.0 and chosen.facing is True
    with pytest.raises(ValueError, match="align"):
        ClampDrawerCfg.from_dict({"align": -0.5})


def test_shadow_camera_replays_a_checkpoint_only_with_a_fixed_encoder() -> None:
    """Verify a replay through an encoder that is still being fitted is refused."""
    from embodichain.extensions.tasks.manipulation.dexterous.diff_shadow_reorient_camera import (
        DiffShadowReorientCameraEnv,
    )

    # The replay scope reads two attributes, so the check needs no simulator.
    env = object.__new__(DiffShadowReorientCameraEnv)
    env.differentiation_spec = SimpleNamespace(checkpoint_replay=True)
    env.train_encoder = True
    with pytest.raises(RuntimeError, match="fits its encoder"):
        with env.checkpoint_replay():
            pass
    assert not env._replaying

    env.train_encoder = False
    with env.checkpoint_replay():
        assert env._replaying
    assert not env._replaying


@pytest.mark.parametrize(
    ("env_id", "task_dir", "expected_agents", "env_file"), TASK_PARAMS
)
def test_standard_diff_mujoco_task_configs_and_agents_validate(
    env_id: str,
    task_dir: Path,
    expected_agents: tuple[str, ...],
    env_file: str,
) -> None:
    """Verify registration, catalog, strict Gym decoding, and paired train-rl agent configs."""
    discover_task_packages()
    execute_init_hooks()

    spec = get_env_spec(env_id)
    assert spec.supports_rl is True

    env_yaml = task_dir / env_file
    catalog = yaml.safe_load((task_dir / "catalog.yaml").read_text())
    assert env_file in {d["config"] for d in catalog["deployments"].values()}
    assert catalog["deployments"][catalog["default_deployment"]]["config"] == "env.yaml"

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
            strategy_opts = dict(cfg["trainer"].get("bptt_options") or {})
            if use_cuda_graph:
                strategy_opts["use_cuda_graph"] = True
            strategy = build_bptt_strategy(mode, **strategy_opts)
            adv = cfg["trainer"].get("adversarial_dr")
            # The trainer's own decoder, so every option of the file is checked.
            diff_cfg = _differentiable_config(
                cfg["trainer"],
                seed=int(cfg["trainer"].get("seed", 0)),
                checkpoint_dir="",
                exp_name=str(cfg["trainer"]["exp_name"]),
                eval_freq=int(cfg["trainer"].get("eval_freq", 0)),
                eval_seed=int(cfg["trainer"].get("eval_seed", 0)),
                use_wandb=False,
            )
            assert normalize_rollout_mode(diff_cfg.rollout_mode) == mode
            strategy.validate_config(diff_cfg, diff_cfg.update_horizon)
            if agent_name.split(".")[0] in {"apg", "shac"}:
                assert diff_cfg.use_cuda_graph is (env_file != "env.camera.yaml")
                if algo_name == "apg" and diff_cfg.use_cuda_graph:
                    assert strategy.track_episode_stats is True
            if adv and adv.get("enabled", True):
                assert len(env_cfg.differentiation.params) > 0


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
@pytest.mark.parametrize(("env_id", "task_dir", "_agents", "env_file"), TASK_PARAMS)
def test_standard_diff_mujoco_task_fd_parity_and_ppo_gpu(
    env_id: str,
    task_dir: Path,
    _agents: tuple[str, ...],
    env_file: str,
    tmp_path: Path,
) -> None:
    """Run GPU FD/CG-SHAC/PPO checks in a fresh process so NoRender never clashes with a shard's native renderer."""
    if (env_id, env_file) in _GPU_CHECKS_ON_OTHER_DEPLOYMENT:
        pytest.skip(f"{env_id} runs its GPU checks on another deployment.")
    if env_id in _FIXED_BASE_TASKS and _dexsim_lacks_static_mocap_adjoint():
        pytest.skip(
            f"{env_id} requires a DexSim pure_mujoco adjoint build with "
            "per-world static mocap root support."
        )
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            env_id,
            str(task_dir),
            str(tmp_path),
            env_file,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            if line.startswith(_SKIP_SENTINEL):
                pytest.skip(line[len(_SKIP_SENTINEL) :])
    assert (
        result.returncode == 0
        and "standard diff mujoco gpu checks passed" in result.stdout
    ), (result.stdout + result.stderr)


def _check_reward_option(
    env: Any, device: torch.device, option_name: str, *, expect_change: bool
) -> None:
    """Replay one rollout with and without the option and compare everything but the reward."""
    assert getattr(env, option_name) is True
    env.reset(seed=11)
    snap_t, snap_m = env.capture_checkpoint_state()
    act_dim = env.single_action_space.shape[-1]
    actions = torch.empty((6, 8, act_dim), device=device).uniform_(-0.25, 0.25)

    def _rollout(option: bool) -> list[tuple[torch.Tensor, ...]]:
        setattr(env, option_name, option)
        steps = []
        with torch.no_grad():
            env.restore_checkpoint_state(tuple(t.clone() for t in snap_t), snap_m)
            for t in range(6):
                obs, rew, terminated, truncated, _ = env.step(actions[t])
                steps.append((obs, terminated, truncated, rew))
        return steps

    with_option, without = _rollout(True), _rollout(False)
    setattr(env, option_name, True)
    for chosen, default in zip(with_option, without):
        # A replay repeats the observation up to the rounding of the contact
        # solver, whose warm start is not part of the checkpoint state.
        assert torch.allclose(chosen[0], default[0], rtol=0.0, atol=1e-5)
        assert torch.equal(chosen[1], default[1])
        assert torch.equal(chosen[2], default[2])
        assert bool(torch.isfinite(chosen[3]).all())
    if expect_change:
        assert any(not torch.equal(a[3], b[3]) for a, b in zip(with_option, without))


def _check_kuka_restore_rolls_back_the_outcome_record(
    env: Any, device: torch.device
) -> None:
    """A rollout that is run again from a checkpoint counts its episodes once."""
    env.reset(seed=11)
    snap_t, snap_m = env.capture_checkpoint_state()
    record = (env._outcomes, env._cursor, env._played)
    before = [buffer.clone() for buffer in record]
    done = torch.ones(env.num_envs, dtype=torch.bool, device=device)
    env._record_outcomes(env._task_state["row"], done, done)
    assert int(env._played.sum()) > int(before[2].sum())
    with torch.no_grad():
        env.restore_checkpoint_state(tuple(t.clone() for t in snap_t), snap_m)
    for buffer, saved in zip(record, before, strict=True):
        assert torch.equal(buffer, saved)


def _check_franka_arm_target_moves_once_per_control_step(
    env: Any, device: torch.device
) -> None:
    """The Isaac Lab action moves the arm target 1% of the way to the action per step."""
    clamp = env._clamp
    env.reset(seed=11)
    start = clamp.view.qpos(env._state)[:, clamp.qadr[:7]].clone()
    action = torch.zeros((env.num_envs, 8), device=device)
    action[:, 0], action[:, 3], action[:, 7] = 1.0, -3.0, -1.0
    with torch.no_grad():
        env.step(action)
    # An action of 1 asks for the upper end of the middle 90% of the range; one
    # below -1 counts as -1.
    middle = 0.5 * (clamp.lower + clamp.upper)
    reach = 0.45 * (clamp.upper - clamp.lower)
    aim = middle + reach * action[:, :7].clamp(-1.0, 1.0)
    expected = (0.01 * aim + 0.99 * start).clamp(middle - reach, middle + reach)
    assert torch.allclose(env._task_state["arm_target"], expected, atol=1e-6)
    assert env.max_episode_steps == 960


def _exercise_standard_diff_mujoco_task_gpu(
    env_id: str,
    task_dir: Path,
    tmp_path: Path,
    env_file: str = "env.yaml",
) -> None:
    """Verify multi-step FD gradients, CG-SHAC vs eager SHAC parity, and PPO rollout on GPU."""
    from embodichain.lab.sim import SimulationManager

    discover_task_packages()
    execute_init_hooks()

    env_yaml = task_dir / env_file
    raw_env = yaml.safe_load(env_yaml.read_text())
    raw_env["num_envs"] = 8
    env_cfg = config_to_cfg(
        raw_env, manager_modules=get_manager_modules(), source_path=env_yaml
    )
    try:
        env = build_env(env_id, base_env_cfg=env_cfg)
    except (NotImplementedError, ValueError) as exc:
        msg = str(exc).lower()
        if (
            "mocap" in msg
            or "equality" in msg
            or (
                env_id in _FIXED_BASE_TASKS
                and "unsupported features" in msg
                and _dexsim_lacks_static_mocap_adjoint()
            )
        ):
            pytest.skip(
                f"{env_id} requires an updated DexSim pure_mujoco adjoint build "
                f"(MR !1815): {exc}"
            )
        raise
    try:
        device = torch.device(env.device)

        if env_file == _ISAACLAB_REWARD_ENV:
            # The Isaac Lab rewards have hard conditions, which a two-point
            # difference steps across, so this deployment gets its own check.
            _check_reward_option(
                env,
                device,
                "_isaaclab_reward",
                expect_change=env_id not in _ISAACLAB_REWARD_EVENT_ONLY,
            )
            if env_id == "DiffFrankaDrawer-v1":
                _check_franka_arm_target_moves_once_per_control_step(env, device)
            return

        if env_file == "env.centering.yaml":
            _check_reward_option(env, device, "_cart_centering", expect_change=True)

        if env_id == "DiffArlNav-v1":
            env.reset(seed=11)
            assert env.single_action_space.shape == (4,)
            # A single control step can take the entire sphere past a wall.
            # Isolate the room from the randomly placed obstacles.
            room = dict(env._task_state)
            room["box_active"] = room["box_active"].clone()
            room["box_active"][:, 6:] = False
            centres = torch.tensor(
                [
                    [0.0, 0.0, 3.0],
                    [0.0, 0.0, 0.25],
                    [0.0, 0.0, -0.36],
                    [0.0, 0.0, 6.5],
                    [-6.5, 0.0, 3.0],
                    [6.5, 0.0, 3.0],
                    [0.0, -4.5, 3.0],
                    [0.0, 4.5, 3.0],
                ],
                device=device,
            )
            gaps = env._clearance(centres, room)
            torch.testing.assert_close(gaps[0], gaps.new_tensor(2.7))
            assert bool((gaps[1:] < 0).all())
            probe = torch.tensor([-0.3, -0.1, 0.1, 0.3], device=device).expand(8, -1)
            # Equal motor states and actions must yield the same thrusts even
            # when the eight worlds have different velocities and attitudes.
            task = dict(env._task_state)
            for key in ("spin_up", "coefficient", "thrust"):
                task[key] = task[key][:1, :1].expand_as(task[key])
            with torch.no_grad():
                _, updated = env._map_interval_action(env._state, probe, task, 0)
                thrust = updated["thrust"]
                torch.testing.assert_close(thrust, thrust[:1].expand_as(thrust))
                assert bool((thrust.diff(dim=1) > 0).all())
                obs, *_ = env.step(probe)
                torch.testing.assert_close(obs[:, 12:16], probe)

        if env_id == "DiffFourbarPole-v1":
            import mujoco

            mj_model = env.dynamics_view._mj_model
            assert int(mj_model.neq) >= 1
            assert int(mj_model.eq_type[0]) == int(mujoco.mjtEq.mjEQ_CONNECT)
            env.reset(seed=11)
            q_init = env.dynamics_view.qpos(env._state)
            # Parallelogram reset keeps coupler=-crank and rocker=+crank.
            torch.testing.assert_close(
                q_init[:, env._q_coupler], -q_init[:, env._q_crank]
            )
            torch.testing.assert_close(
                q_init[:, env._q_rocker], q_init[:, env._q_crank]
            )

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

        # The ant's mean reward moves by about 1e-5 per 1e-3 of action, close to
        # the single-precision resolution of the rollout, so it takes a larger step.
        eps = 3.0e-3 if env_id == "DiffAnt-v1" else 1.0e-3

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
        if env_id not in _CONTACT_SWITCHING_TASKS:
            assert abs(ana - fd) / max(abs(fd), 1.0e-6) < 1.0e-2
        assert bool(torch.isfinite(grad_ana).all()) and float(grad_ana.norm()) > 0.0
        if env_id.startswith("DiffKukaAllegro"):
            _check_kuka_restore_rolls_back_the_outcome_record(env, device)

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
        if (env_id, env_file) in _SCENE_CAMERA_DEPLOYMENTS:
            assert math.isfinite(m_eager["loss"])
            with pytest.raises(RuntimeError, match="CUDA graph"):
                _run_update(use_cuda_graph=True)
        else:
            m_cg, w_cg = _run_update(use_cuda_graph=True)
            assert m_cg["cuda_graph_replayed"] == 1.0
            parity_tol = 2.0e-3 if env_id in _CONTACT_SWITCHING_TASKS else 1.0e-4
            assert abs(m_eager["loss"] - m_cg["loss"]) < parity_tol
            assert abs(m_eager["grad_norm"] - m_cg["grad_norm"]) < parity_tol
            assert float((w_eager - w_cg).abs().max().item()) < parity_tol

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
        env.close(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    try:
        _exercise_standard_diff_mujoco_task_gpu(
            sys.argv[1],
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            sys.argv[4] if len(sys.argv) > 4 else "env.yaml",
        )
    except pytest.skip.Exception as exc:
        print(f"{_SKIP_SENTINEL}{exc.msg or exc}")
    else:
        print("standard diff mujoco gpu checks passed")
