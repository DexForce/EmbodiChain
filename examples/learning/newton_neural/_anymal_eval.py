# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared ANYmal-C config writers, policy evaluation, and teacher playback gate."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import yaml

from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.learning.rl.algo import build_algo
from embodichain.learning.rl.evaluation import evaluate_episodes
from embodichain.learning.rl.train import build_gym_policy_runtime
from embodichain.learning.rl.utils.trainer import Trainer

from ._anymal_bench import _FRAME_DT, _TASK_DIR
from ._artifacts import runtime_info, write_report

__all__ = [
    "evaluate_policy_locomotion",
    "run_teacher_playback_gate",
]


def _load_policy_weights(
    policy: torch.nn.Module, checkpoint: Path, device: torch.device
) -> None:
    """Restore policy weights and rank-0 observation normalizer from a PPO checkpoint."""
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    policy.load_state_dict(payload["policy"])
    normalizers = payload.get("normalizer_by_rank")
    if normalizers:
        policy.load_state_dict(normalizers[0], strict=False)
    policy.eval()


def _make_trainer(runtime: Any, config: dict[str, Any], output: Path) -> Trainer:
    """Build a standard EmbodiChain PPO Trainer without external logging."""
    algorithm = build_algo(
        "ppo", config["algorithm"]["cfg"], runtime.policy, runtime.device
    )
    return Trainer(
        policy=runtime.policy,
        env=runtime.env,
        algorithm=algorithm,
        buffer_size=int(config["trainer"]["buffer_size"]),
        writer=None,
        eval_freq=0,
        save_freq=0,
        checkpoint_dir=str(output),
        exp_name=str(config["trainer"].get("exp_name", "anymal_c_phase3")),
        use_wandb=False,
    )


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _summarize_loss(losses: dict[str, Any]) -> float:
    for key in ("total", "loss"):
        if key in losses:
            return float(losses[key])
    terms = [
        float(v)
        for k, v in losses.items()
        if k.endswith("_loss") and isinstance(v, (int, float))
    ]
    return float(sum(terms)) if terms else 0.0


def _write_dexuni_configs(
    output: Path, *, seed: int, iterations: int = 500, num_envs: int = 4096
) -> tuple[Path, Path]:
    """Write matched official DexUni ANYmal-C flat env and PPO YAML files."""
    output.mkdir(parents=True, exist_ok=True)
    env_cfg = yaml.safe_load((_TASK_DIR / "env.newton.yaml").read_text())
    env_cfg["env"]["episode_context_in_info"] = False
    env_cfg["env"]["record_episode_outcomes"] = False
    env_path = output / "env.dexuni.yaml"
    env_path.write_text(yaml.safe_dump(env_cfg, sort_keys=False))

    ppo_cfg = yaml.safe_load((_TASK_DIR / "agents/ppo.newton.yaml").read_text())
    ppo_cfg["trainer"].update(
        gym_config=str(env_path.resolve()),
        seed=seed,
        num_envs=num_envs,
        iterations=iterations,
        renderer="no-render",
        exp_name="anymal_c_dexuni_teacher",
    )
    steps = int(ppo_cfg["trainer"]["buffer_size"])
    mini = int(ppo_cfg["algorithm"]["cfg"]["num_mini_batches"])
    ppo_cfg["algorithm"]["cfg"]["batch_size"] = num_envs * steps // mini
    ppo_path = output / "ppo.dexuni.yaml"
    ppo_path.write_text(yaml.safe_dump(ppo_cfg, sort_keys=False))
    return env_path, ppo_path


def _write_neural_configs(
    output: Path,
    checkpoint: Path,
    *,
    precision: str,
    outer_cuda_graph: bool,
    compile_model: bool,
    seed: int,
    iterations: int = 500,
    num_envs: int = 4096,
) -> tuple[Path, Path]:
    """Write ANYmalCFlatNeuralBench-v1 env and PPO configs bound to a probes model."""
    output.mkdir(parents=True, exist_ok=True)
    env_cfg = yaml.safe_load((_TASK_DIR / "env.newton.yaml").read_text())
    env_cfg.update(id="ANYmalCFlatNeuralBench-v1", sensor=[])
    env_cfg["env"].update(
        sim_steps_per_control=1,
        episode_context_in_info=False,
        record_episode_outcomes=False,
    )
    env_cfg["physics_config"].update(
        physics_dt=_FRAME_DT,
        num_substeps=1,
        use_cuda_graph=outer_cuda_graph,
        collision_cfg=None,
        solver_cfg={
            "solver_type": "newton_neural",
            "options": {
                "checkpoint": str(checkpoint.resolve()),
                "precision": precision,
                "compile": compile_model,
                "use_cuda_graph": not outer_cuda_graph,
            },
        },
    )
    env_path = output / f"env.neural_{precision}.yaml"
    env_path.write_text(yaml.safe_dump(env_cfg, sort_keys=False))

    ppo_cfg = yaml.safe_load((_TASK_DIR / "agents/ppo.newton.yaml").read_text())
    ppo_cfg["trainer"].update(
        gym_config=str(env_path.resolve()),
        seed=seed,
        num_envs=num_envs,
        iterations=iterations,
        renderer="no-render",
        exp_name=f"anymal_c_neural_ppo_{precision}",
    )
    steps = int(ppo_cfg["trainer"]["buffer_size"])
    mini = int(ppo_cfg["algorithm"]["cfg"]["num_mini_batches"])
    ppo_cfg["algorithm"]["cfg"]["batch_size"] = num_envs * steps // mini
    ppo_path = output / f"ppo.neural_{precision}.yaml"
    ppo_path.write_text(yaml.safe_dump(ppo_cfg, sort_keys=False))
    return env_path, ppo_path


class _EpisodeTrackingWrapper(gym.Wrapper):
    """Accumulate per-step locomotion tracking errors before terminal auto-reset."""

    def __init__(self, env: gym.Env, num_envs: int, device: torch.device) -> None:
        super().__init__(env)
        self._n = num_envs
        self._dev = device
        self._lin_err_sum = torch.zeros(num_envs, device=device)
        self._yaw_err_sum = torch.zeros(num_envs, device=device)
        self._speed_sum = torch.zeros(num_envs, device=device)
        self._cmd_speed_sum = torch.zeros(num_envs, device=device)
        self._count = torch.zeros(num_envs, device=device)

    @property
    def num_envs(self) -> int:
        return self._n

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, **kwargs):
        self._lin_err_sum.zero_()
        self._yaw_err_sum.zero_()
        self._speed_sum.zero_()
        self._cmd_speed_sum.zero_()
        self._count.zero_()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = (
            torch.as_tensor(terminated, device=self._dev, dtype=torch.bool)
            | torch.as_tensor(truncated, device=self._dev, dtype=torch.bool)
        ).reshape(self._n)
        keep = ~done
        metrics = info.get("metrics") if isinstance(info, dict) else None
        if isinstance(metrics, dict):
            if "linear_velocity_error" in metrics:
                self._lin_err_sum += (
                    torch.as_tensor(metrics["linear_velocity_error"], device=self._dev)
                    * keep
                )
            if "yaw_rate_error" in metrics:
                self._yaw_err_sum += (
                    torch.as_tensor(metrics["yaw_rate_error"], device=self._dev) * keep
                )
            if hasattr(self.env.unwrapped, "get_velocity_locomotion_state"):
                st = self.env.unwrapped.get_velocity_locomotion_state()
                self._speed_sum += st.base_lin_vel_b[:, :2].norm(dim=-1) * keep
                self._cmd_speed_sum += st.command[:, :2].norm(dim=-1) * keep
            self._count += keep.float()
            denom = self._count.clamp_min(1.0)
            metrics["episode_mean_linear_velocity_error"] = self._lin_err_sum / denom
            metrics["episode_mean_yaw_rate_error"] = self._yaw_err_sum / denom
            metrics["episode_mean_speed_xy"] = self._speed_sum / denom
            metrics["episode_mean_command_speed_xy"] = self._cmd_speed_sum / denom
        if bool(done.any()):
            self._lin_err_sum[done] = 0.0
            self._yaw_err_sum[done] = 0.0
            self._speed_sum[done] = 0.0
            self._cmd_speed_sum[done] = 0.0
            self._count[done] = 0.0
        return obs, reward, terminated, truncated, info


@torch.no_grad()
def evaluate_policy_locomotion(
    ppo_cfg_path: Path,
    checkpoint: Path,
    *,
    num_envs: int = 256,
    num_episodes: int = 256,
    device: str = "cuda:0",
    seed: int = 123,
) -> dict[str, Any]:
    """Evaluate a locomotion PPO checkpoint with balanced full-horizon episodes."""
    discover_task_packages()
    execute_init_hooks()
    torch_device = torch.device(device)
    ppo_cfg = yaml.safe_load(ppo_cfg_path.read_text())
    rt = build_gym_policy_runtime(
        ppo_cfg,
        device=torch_device,
        num_envs=num_envs,
        headless=True,
        renderer="no-render",
        gpu_id=torch_device.index or 0,
        seed=seed,
    )
    try:
        _load_policy_weights(rt.policy, checkpoint, torch_device)
        max_steps = int(rt.env.unwrapped.max_episode_steps)
        scored: list[dict[str, Any]] = []
        tracked_env = _EpisodeTrackingWrapper(rt.env, num_envs, torch_device)
        summary = evaluate_episodes(
            policy=rt.policy,
            env=tracked_env,
            num_episodes=num_episodes,
            device=torch_device,
            seed=seed,
            episode_allocation="balanced",
            on_scored_episode=scored.append,
        )
        lengths = [int(ep["length"]) for ep in scored]
        returns = [float(ep["return"]) for ep in scored]
        survived = sum(1 for length in lengths if length >= max_steps)
        metrics: dict[str, float] = {}
        for key in (
            "episode_mean_linear_velocity_error",
            "episode_mean_yaw_rate_error",
            "episode_mean_speed_xy",
            "episode_mean_command_speed_xy",
            "linear_velocity_error",
            "yaw_rate_error",
            "root_height",
        ):
            vals = [
                float(ep["metrics"][key])
                for ep in scored
                if key in ep.get("metrics", {})
            ]
            if vals:
                metrics[f"mean_{key}"] = float(np.mean(vals))
        return {
            "num_episodes": len(scored),
            "max_episode_steps": max_steps,
            "survived_full_horizon": survived,
            "survival_rate": survived / max(len(scored), 1),
            "mean_episode_length": float(np.mean(lengths)) if lengths else 0.0,
            "p50_episode_length": float(np.median(lengths)) if lengths else 0.0,
            "mean_return": float(np.mean(returns)) if returns else 0.0,
            "std_return": float(np.std(returns)) if returns else 0.0,
            **metrics,
            "raw_eval_summary": {
                k: float(v)
                for k, v in summary.items()
                if isinstance(v, (int, float)) and math.isfinite(float(v))
            },
        }
    finally:
        rt.close()


def run_teacher_playback_gate(
    output: Path,
    *,
    dynamics_checkpoint: Path,
    teacher_checkpoint: Path,
    precisions: Sequence[str] = ("tf32", "fp16"),
    eval_episodes: int = 256,
    device: str = "cuda:0",
    seed: int = 123,
) -> dict[str, Any]:
    """Go/No-Go gate: run converged DexUni teacher inside SolverNeRD across precisions."""
    output.mkdir(parents=True, exist_ok=True)
    _, dex_ppo = _write_dexuni_configs(output / "gate_cfg", seed=seed, iterations=1)
    results: dict[str, Any] = {
        "dexuni_reference": evaluate_policy_locomotion(
            dex_ppo,
            teacher_checkpoint,
            num_envs=min(eval_episodes, 256),
            num_episodes=eval_episodes,
            device=device,
            seed=seed,
        ),
        "solver_nerd": {},
    }
    for prec in precisions:
        _, neu_ppo = _write_neural_configs(
            output / "gate_cfg",
            dynamics_checkpoint,
            precision=prec,
            outer_cuda_graph=True,
            compile_model=True,
            seed=seed,
            iterations=1,
        )
        res = evaluate_policy_locomotion(
            neu_ppo,
            teacher_checkpoint,
            num_envs=min(eval_episodes, 256),
            num_episodes=eval_episodes,
            device=device,
            seed=seed,
        )
        results["solver_nerd"][prec] = res
        print(
            f"[teacher-gate] SolverNeRD({prec}): "
            f"survival={res['survived_full_horizon']}/{res['num_episodes']} "
            f"({res['survival_rate']*100:.1f}%) "
            f"mean_len={res['mean_episode_length']:.1f} "
            f"ep_lin_err={res.get('mean_episode_mean_linear_velocity_error', float('nan')):.3f} "
            f"mean_ret={res['mean_return']:.2f}",
            flush=True,
        )
    results["runtime"] = runtime_info(device)
    write_report(output / "teacher_gate_report.json", results)
    return results
