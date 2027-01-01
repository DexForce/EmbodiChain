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

import numpy as np
import pytest
import torch
from torch import nn

from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg
from embodichain.learning.rl.algo.apg_actor_critic import differentiable_lambda_returns
from embodichain.learning.rl.algo.common import compute_gae
from embodichain.learning.rl.algo.ppo import clipped_policy_loss
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.utils import OptimizerCfg
from scripts.benchmark.rl.diff_locomotion.algorithms.fitting import fit_actions
from scripts.benchmark.rl.diff_locomotion.algorithms.networks import (
    build_loco_actor_critic,
)
from scripts.benchmark.rl.diff_locomotion.algorithms.targets import make_targets
from scripts.benchmark.rl.diff_locomotion.config import (
    load_variant,
    require_sdk_support,
)
from scripts.benchmark.rl.diff_locomotion.envs.runtime import build_adjoint, is_cuda_oom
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
    arm: str | None,
    tmp_path: Path,
    trace: bool = False,
    horizon: int = 5,
    *,
    split_gradient: bool = False,
    entropy: float = 0.005,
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
    sdk = load_variant(arm).get("sdk_shac", {})
    algo = APGActorCritic(
        APGActorCriticCfg(
            device="cpu",
            optimizer=OptimizerCfg(name="adam", learning_rate=0.002),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=0.005),
            normalize_return=True,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=entropy,
            skip_nonfinite_updates=True,
            **{k: v for k, v in sdk.items() if k == "target_critic_alpha"},
        ),
        policy,
    )
    if getattr(algo, "_target_critic", None) is not None:
        # Distinguish the target and live critic before taking the input gradient.
        algo._target_critic[-1].weight.neg_()
    trainer = SimpleNamespace(
        env=env,
        algorithm=algo,
        policy=policy,
        observation_normalizer=RunningObservationNormalizer(3, "cpu"),
        cfg=SimpleNamespace(
            deterministic_actions=False,
            clip_actions_to_space=True,
            action_adjoint_max_norm=0.1,
            action_adjoint_clip_quantile=0.0,
        ),
    )
    trainer.observation_normalizer.update(torch.randn(31, 3) + 0.1)
    flags = ["--variant", arm] if arm else ["--method", "cg_shac"]
    args = parse_args(["--task", "h1_flat", "--action-adjoint-max-norm", "0.1", *flags])
    graph = graph_strategy(args, load_variant(arm), 630, tmp_path)._cuda_graph_runner
    trainer.bptt_strategy = SimpleNamespace(_cuda_graph_runner=graph)
    if trace:
        graph.trace = WindowTrace(
            trainer, horizon, tmp_path / "windows.jsonl", split_gradient=split_gradient
        )
    graph._allocate_static_buffers(trainer, horizon)
    with algo.rollout_context():
        graph._rollout_and_backward(trainer, horizon, zero_grads_inplace=False)
    return trainer, graph


@pytest.mark.parametrize(
    "arm,gains,alpha",
    [
        ("sdk_reference", (0.05, 1.0), None),
        ("small_heads", (0.01, 0.01), None),
        ("target_critic", (0.05, 1.0), 0.2),
        ("small_heads_target", (0.01, 0.01), 0.2),
    ],
)
def test_sdk_shac_controls(
    arm: str,
    gains: tuple[float, float],
    alpha: float | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the SDK graph with the requested output scales and bootstrap network."""
    from scripts.benchmark.rl.diff_locomotion.runners import differentiable as runner

    controls = load_variant(arm)
    if alpha is not None and not hasattr(APGActorCriticCfg(), "target_critic_alpha"):
        with pytest.raises(RuntimeError, match="target critic support"):
            require_sdk_support(controls)
        return
    require_sdk_support(controls)
    args = parse_args(["--variant", arm, "--task", "h1_flat"])
    env = SimpleNamespace(
        device=torch.device("cpu"),
        obs_dim=5,
        action_dim=3,
        num_envs=4,
        spec=SimpleNamespace(policy_hidden=(8, 8)),
    )
    record = SimpleNamespace(env=env, args=args, controls=controls, folder=tmp_path)
    monkeypatch.setattr(runner, "DifferentiableTrainer", SimpleNamespace)
    trainer = runner._trainer(record, args.total_steps)
    assert type(trainer.bptt_strategy) is runner.TruncatedBPTTStrategy
    assert getattr(trainer.algorithm.cfg, "target_critic_alpha", None) == alpha
    for net, gain in zip((trainer.policy.actor, trainer.policy.critic), gains):
        weight = net[-1].weight.detach()
        torch.testing.assert_close(weight @ weight.T, torch.eye(len(weight)) * gain**2)


def test_modified_shac_uses_the_configured_target_critic(tmp_path: Path) -> None:
    """Match the SDK derivative with intentionally different value networks."""
    variant = load_variant("robust_target")
    control_variant = load_variant("robust_current")
    assert control_variant == dict(load_variant("robust"), sdk_shac={})
    assert variant == dict(control_variant, sdk_shac={"target_critic_alpha": 0.2})
    if not hasattr(APGActorCriticCfg(), "target_critic_alpha"):
        with pytest.raises(RuntimeError, match="target critic support"):
            require_sdk_support(variant)
        return
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        _, control = _rollout("robust_current", tmp_path)
        torch.manual_seed(11)
        standard, expected = _rollout("target_critic", tmp_path)
        torch.manual_seed(11)
        modified, graph = _rollout("robust_target", tmp_path)
    assert not torch.equal(control._g_loss, graph._g_loss)
    assert not torch.equal(control._g_action_grad_buf, graph._g_action_grad_buf)
    torch.testing.assert_close(graph._g_loss, expected._g_loss, rtol=0, atol=0)
    for p, q in zip(
        standard.policy.parameters(), modified.policy.parameters(), strict=True
    ):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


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


@pytest.mark.parametrize("horizon", [1, 5, 16])
def test_fit_with_shac_limits_matches_recursive_action_gradients(
    tmp_path: Path, horizon: int
) -> None:
    """Compare every incoming and outgoing gradient before any policy update."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        # The benchmark uses zero entropy. With a differentiable soft
        # continuation, weighting entropy also changes earlier adjoints.
        _, shac = _rollout("std", tmp_path, trace=True, entropy=0.0, horizon=horizon)
        torch.manual_seed(23)
        _, plain = _rollout("n6", tmp_path, trace=True, entropy=0.0, horizon=horizon)
        torch.manual_seed(23)
        trainer, control = _rollout(
            "fit_shac", tmp_path, trace=True, entropy=0.0, horizon=horizon
        )

    before = control.trace.raw_adjoint
    after = control._g_action_grad_buf
    rows = len(before.flatten(0, 1))
    assert plain.step_adjoint_limit == 0
    assert control.step_adjoint_limit == 0.1
    for graph in (plain, shac):
        torch.testing.assert_close(graph.trace.raw, control.trace.raw, rtol=0, atol=0)
        torch.testing.assert_close(graph._g_rew_buf, control._g_rew_buf, rtol=0, atol=0)
    torch.testing.assert_close(before, -rows * shac.trace.raw_adjoint)
    torch.testing.assert_close(after, -rows * shac._g_action_grad_buf)
    # Only the last action has no future actions influencing its input gradient.
    torch.testing.assert_close(before[-1], plain._g_action_grad_buf[-1])
    if horizon > 1:
        assert (before[:-1] - plain._g_action_grad_buf[:-1]).abs().max() > 1e-4
    assert before.norm(dim=-1).max() > 0.1
    assert after.norm(dim=-1).max() <= 0.100001
    control.trace.record(trainer, 1, {})
    row = json.loads((tmp_path / "windows.jsonl").read_text())
    assert row["step_clipped_rows"] == int((before.double().norm(dim=-1) > 0.1).sum())
    assert row["step_invalid_rows"] == 0
    assert row["step_outgoing_max"] == pytest.approx(0.1)


@pytest.mark.parametrize("arm", ["direct", "n6", "fit_shac"])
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
        dict(actual_fit_steps=5, critic_updates=29, critic_skipped_updates=3), skipped=1
    )
    fresh.count_update(
        dict(actual_fit_steps=6, critic_updates=32, critic_skipped_updates=0), skipped=1
    )
    summary = fresh.finish(2.0, None, RuntimeError("interrupted"))
    assert summary["status"] == summary["stop_reason"] == "crash"
    assert summary["actor_fit_attempts"] == 12 and summary["actor_fit_steps"] == 11
    assert summary["skipped_updates"] == 1
    assert summary["critic_completed_minibatches"] == 61
    assert (
        summary["critic_skipped_minibatches"] == 3
        and summary["critic_skipped_updates"] == 1
    )
    assert "crash" in json.loads((tmp_path / "summary.json").read_text())["status"]


@pytest.mark.parametrize(
    "error, status",
    [
        (torch.cuda.OutOfMemoryError(), "oom"),
        (RuntimeError("Failed to allocate 241565696 bytes on device 'cuda:0'"), "oom"),
        (RuntimeError("Failed to allocate 512 bytes on device 'cpu'"), "crash"),
        (RuntimeError("CUDA error: an illegal memory access was encountered"), "crash"),
    ],
)
def test_training_failure_status(
    tmp_path: Path, error: RuntimeError, status: str
) -> None:
    """Record device allocation failures even when Warp raises RuntimeError."""
    args = parse_args(["--case", "a_raw_h1_cg_shac"])
    RunRecorder(args, {}, tmp_path, 0.0).finish(2.0, 128.0, error)
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["status"] == saved["stop_reason"] == status
    assert saved["oom_count"] == int(status == "oom")
    assert saved["crash"] == f"{type(error).__name__}: {error}"


def test_memory_probe_error_output() -> None:
    """Classify the error text retained when a subprocess exits before reporting."""
    assert is_cuda_oom("RuntimeError: Failed to allocate 1024 bytes on device 'cuda:1'")
    assert is_cuda_oom("Warp CUDA error 2: out of memory (in function wp_alloc_device)")
    assert is_cuda_oom("torch.OutOfMemoryError: CUDA out of memory.")
    assert not is_cuda_oom("RuntimeError: CPU allocator out of memory")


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


@pytest.mark.parametrize("terminal_at", [0, 8])
def test_alive_bonus_with_fixed_boundaries(
    terminal_at: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Separate the direct pathwise gradient from the effect on unnormalized GAE."""

    def step(env: _RolloutEnv, a: torch.Tensor) -> tuple:
        env.index += 1
        x = 0.90 * env.obs + 0.05 * a
        done = torch.full((env.num_envs,), env.index == terminal_at)
        env.obs = torch.where(done[:, None], torch.zeros_like(x), x)
        return (
            env.obs,
            x.mean(1) + bonus,
            done,
            torch.zeros_like(done),
            {"terminal_observation": x},
        )

    monkeypatch.setattr(_RolloutEnv, "step", step)
    duration = terminal_at or 16
    with torch.random.fork_rng(devices=[]):
        for arm in ("direct", "n6"):
            bonus = 0.0
            torch.manual_seed(37)
            _, base = _rollout(arm, tmp_path, horizon=16)
            bonus = 0.02 * 2.5
            torch.manual_seed(37)
            _, shifted = _rollout(arm, tmp_path, horizon=16)
            assert float(base._g_action_grad_buf.norm()) > 0
            torch.testing.assert_close(
                shifted._g_action_grad_buf, base._g_action_grad_buf, rtol=0, atol=0
            )
            change = bonus * sum(0.99 ** (t % duration) for t in range(16)) / 16
            assert float(shifted._g_obj - base._g_obj) == pytest.approx(
                change, abs=2.0e-7
            )

    values = torch.zeros(1, 25)
    done = values.bool()
    if terminal_at:
        done[:, terminal_at - 1] = True
    adv, _ = compute_gae(
        dict(
            reward=values + bonus,
            value=values,
            done=done,
            terminated=done,
            truncated=values.bool(),
        ),
        0.99,
        0.95,
    )
    logratio = torch.zeros_like(adv, requires_grad=True)
    (g,) = torch.autograd.grad(clipped_policy_loss(logratio, adv, 0.2), logratio)
    expected = bonus * sum((0.99 * 0.95) ** t for t in range(terminal_at or 24))
    assert float(-24 * g[0, 0]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "flags",
    [
        ["--variant", "robust"],
        ["--variant", "n6", "--nabla-minibatch-size", "256"],
        ["--variant", "direct", "--num-envs", "1"],
    ],
)
def test_gradient_split_rejects_incompatible_rollouts(flags: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--task", "h1_flat", "--split-gradient", *flags])


def test_shac_split_checks_the_recorded_gradient(tmp_path: Path) -> None:
    """Compare independent backpropagation on two environment groups with the trace."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        trainer, graph = _rollout("direct", tmp_path, trace=True, split_gradient=True)
        graph._bind_env_to_static_state(trainer.env, obs=graph._out_obs)
        rng = torch.random.get_rng_state()
        x = graph._g_actor_obs_buf.flatten(0, 1).detach()
        raw = graph.trace.raw.detach().requires_grad_()
        clipped = torch.maximum(
            torch.minimum(raw, graph._g_action_high), graph._g_action_low
        )
        (derivative,) = torch.autograd.grad(
            clipped, raw, graph._g_action_grad_buf.detach()
        )
        group = (
            torch.randperm(15, generator=torch.Generator().manual_seed(20261226)) < 7
        )
        model = trainer.policy.actor
        parts = []
        for side in (group, ~group):
            result = model(x).view_as(raw)[:, side]
            grads = torch.autograd.grad(
                result, tuple(model.parameters()), derivative[:, side]
            )
            parts.append(torch.cat([v.flatten() for v in grads]).double())
        expected = float(nn.functional.cosine_similarity(*parts, dim=0))
        graph.trace.record(trainer, 1, {})
        assert torch.equal(torch.random.get_rng_state(), rng)
    row = json.loads((tmp_path / "windows.jsonl").read_text())
    assert row["split_reference_norm"] > 0
    assert row["split_gradient_cosine"] == pytest.approx(expected, abs=2e-6)
    assert row["split_gradient_error"] < 5e-5


@pytest.mark.parametrize("split_gradient", [True, False])
def test_aligned_fit_probe_matches_separate_updates(
    tmp_path: Path, split_gradient: bool
) -> None:
    """Measure first and last errors without changing either fit or random stream."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        trainer, graph = _rollout(
            "n6", tmp_path, trace=True, split_gradient=split_gradient
        )
        actor = trainer.policy.actor
        reference = copy.deepcopy(actor)
        x = graph._g_actor_obs_buf.flatten(0, 1).detach()
        slopes = graph._g_action_grad_buf.flatten(0, 1).detach()
        batch = make_targets(
            actor(x), slopes, torch.ones(len(x)), step_rms=0.08, bound=6.0
        )

        def fit(
            model: nn.Module, steps: int, opt: torch.optim.Optimizer, observe=None
        ) -> None:
            fit_actions(
                model,
                model.parameters(),
                opt,
                x,
                batch,
                steps=steps,
                batch_size=0,
                max_grad_norm=1.0,
                observe=observe,
            )

        def error() -> float:
            live = batch.weights.bool()
            return float(
                (reference(x).detach()[live] - batch.actions[live])
                .square()
                .mean()
                .sqrt()
            )

        opt = torch.optim.Adam(reference.parameters(), lr=0.002)
        fit(reference, 1, opt)
        first = error()
        fit(reference, 5, opt)
        rng = torch.random.get_rng_state()
        watch = graph.trace.observe_fit(batch, slopes, lambda: actor(x))
        fit(actor, 6, torch.optim.Adam(actor.parameters(), lr=0.002), watch)
        graph.trace.record(trainer, 1, {})
        assert torch.equal(torch.random.get_rng_state(), rng)
        for a, b in zip(actor.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    sample = json.loads((tmp_path / "windows.jsonl").read_text())
    assert sample["target_error_initial"] == pytest.approx(0.08)
    assert sample["target_error_first"] == pytest.approx(first)
    assert sample["target_error_final"] == pytest.approx(error())
    if split_gradient:
        assert sample["split_reference_norm"] > 0
        assert sample["split_gradient_error"] < 5e-5
        assert abs(sample["split_gradient_cosine"]) <= 1
    else:
        assert "split_gradient_cosine" not in sample


@pytest.mark.parametrize("fail_training", [False, True])
def test_teardown_failure_prevents_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_training: bool
) -> None:
    """Close both environments and preserve the first failure in the summary."""
    from scripts.benchmark.rl.diff_locomotion.runners import differentiable, train

    closed = []

    class Env:
        def __init__(self, task: str, *, eval_mode: bool, **kwargs: Any) -> None:
            self.evaluation = eval_mode

        def close(self) -> None:
            closed.append(self.evaluation)
            if self.evaluation:
                raise ValueError("evaluation cleanup failed")

    def rollout(*args: Any) -> None:
        if fail_training:
            raise RuntimeError("training failed")

    monkeypatch.setitem(
        sys.modules,
        "scripts.benchmark.rl.diff_locomotion.envs.env",
        SimpleNamespace(IsaacVelocityDiffEnv=Env),
    )
    monkeypatch.setattr(train, "runtime_versions", dict)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "cpu")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(differentiable, "train_differentiable", rollout)
    args = parse_args(
        ["--task", "h1_flat", "--variant", "robust", "--out-dir", str(tmp_path)]
    )
    expected = "training failed" if fail_training else "evaluation cleanup failed"
    with pytest.raises(RuntimeError if fail_training else ValueError, match=expected):
        train.run_training(args)
    assert closed == [True, False]
    (result,) = tmp_path.glob("*/*/summary.json")
    data = json.loads(result.read_text())
    assert data["status"] == data["stop_reason"] == "crash"
    assert expected in data["crash"]


def test_substep_trace_is_optional_and_requires_compatible_physics() -> None:
    flags = ["--task", "h1_rough", "--variant", "startup"]
    assert not hasattr(parse_args(flags), "trace_substeps")
    assert parse_args([*flags, "--trace-substeps"]).trace_substeps
    for extra in (
        ["--task", "go2_rough"],
        ["--variant", "q8"],
        ["--enable-physics-dr"],
        ["--precision", "fp32"],
        ["--deterministic"],
        ["--enable-multiccd"],
    ):
        with pytest.raises(SystemExit):
            parse_args([*flags, "--trace-substeps", *extra])


def test_substep_trace_stops_at_first_excess_and_respects_resets(
    tmp_path: Path,
) -> None:
    from scripts.benchmark.rl.diff_locomotion.experiments.substeps import SubstepTrace

    env = SimpleNamespace(
        device="cpu",
        task_id="test",
        dt=0.005,
        num_envs=2,
        control_substeps=2,
        joint_names=["knee"],
        nq=8,
        nv=7,
        num_joints=1,
    )
    probe = SubstepTrace(env, 3, tmp_path)
    for t in range(3):
        states, actions = probe.buffers(t)
        states.zero_()
        states[:, :, 0] = torch.arange(3).view(-1, 1) + 2 * t
        actions.fill_(t + 1)
    states[2, 0, -1] = 123.0
    probe.record(1)
    assert not (tmp_path / "extreme.npz").exists()
    with np.load(tmp_path / "first.npz", allow_pickle=False) as data:
        assert data["state"].shape == (6, 15)
        np.testing.assert_array_equal(data["action"][:, 0], [1, 1, 2, 2, 3, 3])
        assert data["recorded"][-1, -1] == 123
    # Scene one resets at the start of control step two. Its subsequent states
    # form a new continuous segment. An even larger later event must be ignored.
    probe.buffers(0)[0][-1, 1, 0] = -3
    states[1, 1, -1] = -11000
    states[2, 0, -1] = 12000
    probe.record(2)
    probe.record(3)
    with np.load(tmp_path / "extreme.npz", allow_pickle=False) as data:
        assert data["scene"] == 1 and data["update"] == 2
        np.testing.assert_array_equal(data["state"][:, 0], [2, 3, 4])
        np.testing.assert_array_equal(data["action"][:, 0], [2, 2, 3])
        assert data["recorded"][-1, -1] == -11000
        assert data["task"] == "test" and data["dt"] == 0.005
        assert data["joints"].tolist() == ["knee"]
