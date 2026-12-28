# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""CPU coverage of the shared rollout and evaluation boundaries."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg
from embodichain.learning.rl.algo.apg_actor_critic import differentiable_lambda_returns
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.utils import OptimizerCfg
from scripts.benchmark.rl.diff_locomotion.config import load_variant
from scripts.benchmark.rl.diff_locomotion.envs.runtime import build_adjoint
from scripts.benchmark.rl.diff_locomotion.evaluation import eval_policy, transfer
from scripts.benchmark.rl.diff_locomotion.experiments.diagnostics import WindowTrace
from scripts.benchmark.rl.diff_locomotion.experiments.startup import (
    align_critic,
    make_schedule,
)
from scripts.benchmark.rl.diff_locomotion.runners.checkpoints import (
    load_portable_policy,
    replay_reward,
    save_portable_checkpoint,
)
from scripts.benchmark.rl.diff_locomotion.runners.controls import graph_strategy
from scripts.benchmark.rl.diff_locomotion.runners.networks import (
    build_loco_actor_critic,
)
from scripts.benchmark.rl.diff_locomotion.runners.options import parse_args
from scripts.benchmark.rl.diff_locomotion.runners.progress import RunRecorder
from scripts.benchmark.rl.diff_locomotion.runners.supermimic import _td_lambda


class _RolloutEnv:
    """Small differentiable dynamics with both terminations and auto-resets."""

    def __init__(self) -> None:
        self.num_envs = 15
        self.device = torch.device("cpu")
        self.obs = torch.randn(self.num_envs, 3)
        self.single_observation_space = SimpleNamespace(shape=(3,))
        self.single_action_space = SimpleNamespace(
            shape=(3,), low=torch.full((3,), -0.47), high=torch.full((3,), 0.47)
        )
        self.index = 0
        self.action_dim = 3
        self._last_obs_noise = torch.ones(self.num_envs, 6)
        self._step_count = torch.ones(self.num_envs)
        self.rows = torch.arange(self.num_envs)

    def capture_checkpoint_state(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]]:
        return (self.obs,), {"step_count": torch.tensor(self.index)}

    def restore_checkpoint_state(
        self, raw: tuple[torch.Tensor, ...], meta: dict[str, Any]
    ) -> torch.Tensor:
        self.obs = raw[0]
        self.index = int(meta["step_count"])
        self.meta = meta
        return self.obs

    def step(
        self, a: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        self.index += 1
        x = 0.85 * self.obs + 0.25 * a + a.sin() * 0.10
        reward = (x.cos() * 0.2 + 0.3 * a - 0.07 * a.square()).sum(-1)
        term = (self.rows + self.index) % 7 == 0
        trunc = ((self.rows + 2 * self.index) % 11 == 0) & ~term
        self.obs = torch.where((term | trunc)[:, None], torch.ones_like(x) * 0.11, x)
        info = dict(
            terminal_observation=x,
            continuation=0.95 + 0.02 * x[:, 0].sin(),
            valid=self.rows % 13 != 0,
            next_valid=(self.rows + self.index) % 17 != 0,
        )
        info.update(
            reset_velocity_candidate=self._last_obs_noise,
            command_heading_candidate=self.rows,
            reset_heading_candidate=self.rows,
        )
        return self.obs, reward, term, trunc, info


def _rollout(
    arm: str | None, tmp_path: Path, trace: bool = False
) -> tuple[SimpleNamespace, Any]:
    env = _RolloutEnv()
    policy = build_loco_actor_critic(
        3,
        3,
        env.device,
        hidden=(16, 8),
        initial_std=0.3,
        actor_obs_norm=False,
        critic_obs_norm=False,
    )
    algo = APGActorCritic(
        APGActorCriticCfg(
            device="cpu",
            optimizer=OptimizerCfg(name="adam", learning_rate=0.002),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.005),
            normalize_return=True,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.005,
            skip_nonfinite_updates=True,
        ),
        policy,
    )
    trainer = SimpleNamespace(
        env=env,
        algorithm=algo,
        policy=policy,
        observation_normalizer=RunningObservationNormalizer(3, "cpu"),
        cfg=SimpleNamespace(
            deterministic_actions=False,
            clip_actions_to_space=True,
            action_adjoint_max_norm=0.1,
        ),
    )
    trainer.observation_normalizer.update(torch.randn(31, 3) + 0.1)
    flags = ["--variant", arm] if arm else ["--method", "cg_shac"]
    args = parse_args(["--task", "h1_flat", *flags])
    graph = graph_strategy(args, load_variant(arm), 630, tmp_path)._cuda_graph_runner
    trainer.bptt_strategy = SimpleNamespace(_cuda_graph_runner=graph)
    if trace:
        graph.trace = WindowTrace(trainer, 5, tmp_path / "windows.jsonl")
    graph._allocate_static_buffers(trainer, 5)
    with algo.rollout_context():
        graph._rollout_and_backward(trainer, 5, zero_grads_inplace=False)
    return trainer, graph


def test_rollout_matches_native_shac_before_actor_update(tmp_path: Path) -> None:
    """Use the actual learner on the CPU path that precedes CUDA capture."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        baseline, original = _rollout(None, tmp_path)
        torch.manual_seed(11)
        trainer, runner = _rollout("robust", tmp_path)
    for key in (
        "_g_critic_in_buf",
        "_g_obs_raw_buf",
        "_g_critic_succ_buf",
        "_g_rew_buf",
        "_g_cont_buf",
        "_g_done_buf",
        "_g_critic_w_buf",
        "_g_loss",
        "_g_obj",
        "_g_ent",
        "_out_obs",
    ):
        torch.testing.assert_close(
            getattr(original, key), getattr(runner, key), rtol=0, atol=0
        )
    for p, q in zip(
        baseline.policy.parameters(), trainer.policy.parameters(), strict=True
    ):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    runner._bind_env_to_static_state(trainer.env, obs=runner._out_obs)
    runner._saved = copy.deepcopy(trainer.policy.actor).eval().requires_grad_(False)
    runner._index = 1
    trainer.algorithm.optimizer.step()
    readings = {}
    runner._finish_actor(trainer, readings)
    assert readings["shac_actual_rms"] <= 0.0010001
    assert readings["shac_ref_error"] < 0.0005


def test_trace_observes_existing_draws_without_perturbing_them(tmp_path: Path) -> None:
    """Use the same rollout three times to exercise target replay and row matches."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        plain, _ = _rollout("direct", tmp_path)
        rng = torch.random.get_rng_state()
        torch.manual_seed(37)
        trainer, graph = _rollout("direct", tmp_path, trace=True)
        for window in range(1, 4):
            graph.trace.record(trainer, window, {})
        assert torch.equal(torch.random.get_rng_state(), rng)
        assert torch.equal(plain.env.obs, trainer.env.obs)
    records = [
        json.loads(r) for r in (tmp_path / "windows.jsonl").read_text().splitlines()
    ]
    assert records[1]["target_normalized"] != records[1]["target_identity"]
    assert records[2]["reset_velocity_matches"] == records[2]["rows"] == 75
    assert records[2]["sensor_matches"] == records[2]["sensor_rows"] == 60


@pytest.mark.parametrize("arm", ["direct", "n6"])
def test_advancing_generators_is_replay_only(arm: str, tmp_path: Path) -> None:
    """Explicit checkpoint restore must still restore all random streams."""
    args = parse_args(["--variant", arm, "--task", "h1_flat"])
    graph = graph_strategy(args, load_variant(arm), 630, tmp_path)._cuda_graph_runner
    env = _RolloutEnv()
    graph._in_state = (env.obs,)
    meta = {
        "rng_state": 1,
        "obs_noise_rng_state": 2,
        "cmd_rng_state": 3,
        "step_count": 7,
    }
    graph._in_meta = dict(meta)
    graph._bind_env_to_static_state(env, obs=env.obs)
    assert env.meta == {"step_count": 7}
    graph._bind_env_to_static_state(env)
    assert env.meta == meta


def test_warmup_and_normalizer_rebase() -> None:
    """Rebasing preserves the first affine output, including unscaled inputs."""
    layer = nn.Linear(3, 2)
    inputs = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    prev = layer(inputs)
    mean = torch.tensor([1.0, 2.0, 3.0])
    std = torch.tensor([2.0, 4.0, 6.0])
    mask = torch.tensor([True, False, True])
    align_critic(layer, mean * 0, std * 0 + 1, mean, std, mask)
    torch.testing.assert_close(
        layer(torch.where(mask, (inputs - mean) / std, inputs)), prev
    )
    opt = torch.optim.Adam(layer.parameters(), lr=0.002)
    schedule = make_schedule(opt, 630, 0.08, warmup=20)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0001)
    for _ in range(19):
        opt.step()
        schedule.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.002)


def test_portable_policy_retains_mask_and_variant(tmp_path: Path) -> None:
    """Round-trip external normalization through both policy export formats."""
    cpu = torch.device("cpu")
    policy = build_loco_actor_critic(
        3, 2, cpu, hidden=(8,), actor_obs_norm=False, critic_obs_norm=False
    )
    mask = torch.tensor([True, False, True])
    norm = RunningObservationNormalizer(3, cpu, mask)
    norm.update(torch.tensor([[1.0, 2.0, 3.0], [3.0, 5.0, 8.0]]))
    env = SimpleNamespace(
        reward_mode="diff_smooth_v2",
        obs_dim=3,
        action_dim=2,
        joint_names=["a", "b"],
        _q_default=torch.zeros(2),
        spec=SimpleNamespace(action_scale=0.5, action_clip=4.0, policy_hidden=(8,)),
    )
    path = tmp_path / "policy.pt"
    save_portable_checkpoint(
        path,
        task_id="unit",
        method="cg_shac",
        seed=23,
        env=env,
        policy=policy,
        obs_normalizer=norm,
        env_steps=100,
        wall_sec=1.0,
        eval_metrics={"eval_success": 0.5},
        variant="robust",
    )
    info, loaded, external = load_portable_policy(path, cpu)
    assert info["variant"] == "robust"
    assert replay_reward(info, None) == "diff_smooth_v2"
    assert replay_reward(info, "diff_smooth") == "diff_smooth"
    with pytest.raises(ValueError, match="--reward-mode"):
        replay_reward({}, None)
    x = torch.ones(4, 3)
    expected = policy.actor(norm.normalize(x))
    torch.testing.assert_close(loaded.actor(external.normalize(x)), expected)
    packed = transfer.extract_actor(loaded, external, info)
    actor, mean, std = transfer.build_actor(packed, cpu)
    torch.testing.assert_close(actor((x - mean) / std), expected)


def test_eval_prints_recorded_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Use the evaluator's exact field names in the standalone CLI."""
    metrics = dict(
        eval_success=0.9,
        eval_strict_success=0.8,
        eval_survival_rate=1.0,
        eval_error_vel_xy=0.2,
        eval_error_vel_yaw=0.1,
        eval_contact_slip_mps=0.03,
        eval_mech_work_jpm=123.4,
    )
    result = dict(task_id="unit", method="cg_shac", seed=11, metrics=metrics)
    monkeypatch.setattr(eval_policy, "evaluate_checkpoint", lambda *a, **kw: result)
    monkeypatch.setattr(sys, "argv", ["eval_policy", "--checkpoints", "policy.pt"])
    eval_policy.main()
    assert "123.4 J/m" in capsys.readouterr().out


def test_historical_supermimic_timeout_counterexample() -> None:
    """Document the real-value control's cross-episode target in the report."""
    rewards = torch.tensor([[1.0], [100.0]])
    continuation = torch.ones_like(rewards)
    historical = _td_lambda(rewards, continuation, torch.zeros(3, 1), 0.99, 1.0)
    local = differentiable_lambda_returns(
        rewards,
        torch.tensor([[2.0], [0.0]]),
        continuation,
        torch.tensor([[True], [False]]),
        gamma=0.99,
        gae_lambda=1.0,
    )
    assert historical[0].item() == pytest.approx(100.0)
    assert local[0].item() == pytest.approx(2.98)


def test_recorder_early_stop_and_update_counts(tmp_path: Path) -> None:
    """Use trained checkpoints for early stop and separate windows from minibatches."""
    args = parse_args(["--case", "a_raw_h1_cg_shac"])
    record = RunRecorder(args, {}, tmp_path, 0.0)
    record.records = [{"env_steps": 0, "eval_success": 1.0}]
    for i in range(1, 4):
        record.records.append({"env_steps": 10 * i, "eval_success": 0.8})
    record._check_early_stop(20 + args.early_stop_converged_extra)
    assert not record.stopped
    record._check_early_stop(30 + args.early_stop_converged_extra)
    assert record.stop_reason == "converged_plus_10m"
    record = RunRecorder(args, {}, tmp_path, 0.0)
    row = dict(eval_return=0.0, eval_success=0.0, eval_survival_rate=0.01)
    record.records = [dict(row, env_steps=i * args.eval_interval) for i in range(11)]
    record._check_early_stop(args.early_stop_nonconv_min_steps)
    assert record.stop_reason == "early_stop_non_convergent"
    args = parse_args(["--variant", "f6", "--task", "h1_flat"])
    fresh = RunRecorder(args, load_variant("f6"), tmp_path, 0.0)
    fresh.count_update(
        dict(actual_fit_steps=5, critic_updates=29, critic_skipped_updates=3)
    )
    fresh.count_update(
        dict(actual_fit_steps=6, critic_updates=32, critic_skipped_updates=0)
    )
    summary = fresh.finish(2.0, None, RuntimeError("interrupted"))
    assert summary["status"] == summary["stop_reason"] == "crash"
    assert summary["actor_fit_attempts"] == 12 and summary["actor_fit_steps"] == 11
    assert summary["critic_completed_minibatches"] == 61
    assert (
        summary["critic_skipped_minibatches"] == 3
        and summary["critic_skipped_updates"] == 1
    )
    assert "crash" in json.loads((tmp_path / "summary.json").read_text())["status"]


def test_adjoint_checks_effective_backend_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old solver may reject or silently ignore an override."""

    def install(builder: Any) -> None:
        module = SimpleNamespace(MuJoCoAdjointCfg=SimpleNamespace(for_rl=builder))
        monkeypatch.setitem(sys.modules, "dexsim.engine.newton_physics", module)

    install(lambda **kw: SimpleNamespace(**kw))
    cfg = build_adjoint(deterministic=True, hfield_contact_mode="manifold")
    assert cfg.deterministic and cfg.hfield_contact_mode == "manifold"
    install(
        lambda **kw: SimpleNamespace(
            deterministic=False, hfield_contact_mode="manifold"
        )
    )
    with pytest.raises(RuntimeError, match="ignored"):
        build_adjoint(deterministic=True)
    install(lambda: None)
    with pytest.raises(RuntimeError, match="for_rl"):
        build_adjoint()
