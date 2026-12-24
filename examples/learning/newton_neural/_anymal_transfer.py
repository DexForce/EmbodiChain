# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Phase 3 ANYmal-C ContactInputProbes training, teacher gate, and PPO transfer."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict
from itertools import islice
import math
from pathlib import Path
import time
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import yaml

from embodichain.extensions.solvers.physics.newton_neural.provider import (
    _physics_fingerprint,
)
from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.learning.rl.algo import build_algo
from embodichain.learning.rl.evaluation import (
    convert_policy_action_for_env,
    evaluate_episodes,
    infer_policy_action,
)
from embodichain.learning.rl.train import build_gym_policy_runtime
from embodichain.learning.rl.utils.trainer import Trainer

from ._anymal_bench import _FRAME_DT, _TASK_DIR
from ._artifacts import runtime_info, split_worlds, write_report

__all__ = [
    "collect_broad_probes_dataset",
    "evaluate_policy_locomotion",
    "run_teacher_playback_gate",
    "train_dexuni_teacher",
    "train_neural_ppo_and_eval_transfer",
    "train_probes_dynamics",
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


def train_dexuni_teacher(
    output: Path,
    *,
    iterations: int = 500,
    num_envs: int = 4096,
    checkpoint_updates: Sequence[int] = (100, 250, 500),
    eval_episodes: int = 256,
    device: str = "cuda:0",
    seed: int = 42,
) -> dict[str, Any]:
    """Train the official DexUni ANYmal-C PPO teacher and record baseline metrics."""
    discover_task_packages()
    execute_init_hooks()
    torch_device = torch.device(device)
    _, ppo_path = _write_dexuni_configs(
        output, seed=seed, iterations=iterations, num_envs=num_envs
    )
    ppo_cfg = yaml.safe_load(ppo_path.read_text())
    save_set = {int(u) for u in checkpoint_updates if 1 <= int(u) <= iterations}
    save_set.add(iterations)
    saved_paths: dict[str, str] = {}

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
        trainer = _make_trainer(rt, ppo_cfg, output)
        trainer.algorithm.bind_schedule(total_updates=iterations)
        _sync_device(torch_device)
        t0 = time.perf_counter()
        for update in range(1, iterations + 1):
            trainer._collect_rollout()
            batch = trainer.buffer.get(flatten=False)
            losses = trainer.algorithm.update(batch)
            trainer.num_updates += 1
            if update in save_set:
                ckpt = output / f"teacher_update_{update:04d}.pt"
                trainer.save_checkpoint(ckpt)
                saved_paths[str(update)] = str(ckpt.resolve())
            if update % 50 == 0 or update == iterations:
                mean_r = float(batch["reward"].mean())
                print(
                    f"[dexuni-teacher] update={update}/{iterations} "
                    f"mean_step_reward={mean_r:.4f} loss={_summarize_loss(losses):.4f}",
                    flush=True,
                )
        _sync_device(torch_device)
        train_wall_s = time.perf_counter() - t0
    finally:
        rt.close()

    final_ckpt = Path(saved_paths[str(iterations)])
    eval_report = evaluate_policy_locomotion(
        ppo_path,
        final_ckpt,
        num_envs=min(eval_episodes, 256),
        num_episodes=eval_episodes,
        device=device,
        seed=seed + 1000,
    )
    report = {
        "iterations": iterations,
        "num_envs": num_envs,
        "seed": seed,
        "train_wall_s": round(train_wall_s, 2),
        "checkpoints": saved_paths,
        "dexuni_eval": eval_report,
        "runtime": runtime_info(torch_device),
    }
    write_report(output / "teacher_report.json", report)
    print(
        f"[dexuni-teacher] done in {train_wall_s:.1f}s | "
        f"survival={eval_report['survived_full_horizon']}/{eval_report['num_episodes']} "
        f"({eval_report['survival_rate']*100:.1f}%) "
        f"mean_len={eval_report['mean_episode_length']:.1f} "
        f"mean_ret={eval_report['mean_return']:.2f}",
        flush=True,
    )
    return report


@torch.no_grad()
def collect_broad_probes_dataset(
    output: Path,
    teacher_dir: Path,
    *,
    num_worlds: int = 1024,
    frames_per_world: int = 2048,
    shard_frames: int = 256,
    device: str = "cuda:0",
    seed: int = 42,
) -> dict[str, Any]:
    """Collect a stratified 4-regime broad-coverage ContactInputProbes dataset.

    Worlds are interleaved by ``world % 4`` so train/validation/test world splits
    receive identical coverage across all four regimes:
      0: Off-policy drops/tilts + smooth/held/near-state joint target commands
      1: Random Gaussian PPO actions (std in {0.35, 0.75, 1.5, 2.5})
      2: Early/mid DexUni teachers (updates 100 & 250) + exploration noise
      3: Converged DexUni teacher (final update) + action perturbations
    """
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from newton_neural.contacts import ContactInputProbes
    from newton_neural.data import TrajectoryWriter
    from newton_neural.models import FlashNeRD
    from newton_neural.systems import SystemArticulation

    discover_task_packages()
    execute_init_hooks()
    if num_worlds <= 0 or num_worlds % 4 != 0:
        raise ValueError("num_worlds must be positive and divisible by 4")
    if frames_per_world <= 0 or shard_frames <= 0:
        raise ValueError("frames_per_world and shard_frames must be positive")

    teacher_report = yaml.safe_load((teacher_dir / "teacher_report.json").read_text())
    ckpts = teacher_report["checkpoints"]
    ckpt_keys = sorted(int(k) for k in ckpts)
    early_ckpt = Path(ckpts[str(ckpt_keys[0])])
    mid_ckpt = Path(ckpts[str(ckpt_keys[len(ckpt_keys) // 2])])
    final_ckpt = Path(ckpts[str(ckpt_keys[-1])])

    torch_device = torch.device(device)
    output.mkdir(parents=True, exist_ok=True)
    _, ppo_path = _write_dexuni_configs(
        output / "collector_cfg", seed=seed, iterations=1, num_envs=num_worlds
    )
    ppo_cfg = yaml.safe_load(ppo_path.read_text())

    rt = build_gym_policy_runtime(
        ppo_cfg,
        device=torch_device,
        num_envs=num_worlds,
        headless=True,
        renderer="no-render",
        gpu_id=torch_device.index or 0,
        seed=seed,
    )
    try:
        env = rt.env.unwrapped
        backend = get_newton_backend(env.sim.get_world())
        model = backend.model
        system = SystemArticulation.from_model(model, control=("joint_target_q",))
        binding = system.bind(model)
        probes = ContactInputProbes.from_model(model, system, bodies="*_FOOT")
        nerd = FlashNeRD(system, contact_input=probes, frame_dt=_FRAME_DT).to(
            torch_device
        )
        nerd.metadata = {
            "robot": "anymal_c",
            "contact_mode": "probes",
            "embodichain_physics_sha256": _physics_fingerprint(model, binding),
            "collection_protocol": "phase3_stratified_4regime_probes_v1",
        }
        nerd.save(output / "untrained.pt")
        sensor = probes.sensor(model, binding)

        # Build three frozen policy copies for regimes 2 and 3.
        policy_early = deepcopy(rt.policy).to(torch_device)
        policy_mid = deepcopy(rt.policy).to(torch_device)
        policy_final = deepcopy(rt.policy).to(torch_device)
        _load_policy_weights(policy_early, early_ckpt, torch_device)
        _load_policy_weights(policy_mid, mid_ckpt, torch_device)
        _load_policy_weights(policy_final, final_ckpt, torch_device)

        # Regime masks interleaved across world IDs for balanced world splits.
        world_ids = torch.arange(num_worlds, device=torch_device, dtype=torch.long)
        r0_ids = world_ids[world_ids % 4 == 0]
        r1_ids = world_ids[world_ids % 4 == 1]
        r2_early_ids = world_ids[world_ids % 8 == 2]
        r2_mid_ids = world_ids[world_ids % 8 == 6]
        r3_ids = world_ids[world_ids % 4 == 3]

        # Stratified noise scales per world.
        gen = torch.Generator(device=torch_device).manual_seed(seed)
        r1_stds = torch.tensor([0.35, 0.75, 1.5, 2.5], device=torch_device)[
            torch.arange(len(r1_ids), device=torch_device) % 4
        ].unsqueeze(-1)
        r2_early_stds = torch.tensor([0.0, 0.3, 0.7], device=torch_device)[
            torch.arange(len(r2_early_ids), device=torch_device) % 3
        ].unsqueeze(-1)
        r2_mid_stds = torch.tensor([0.0, 0.25, 0.6], device=torch_device)[
            torch.arange(len(r2_mid_ids), device=torch_device) % 3
        ].unsqueeze(-1)
        r3_stds = torch.tensor([0.0, 0.15, 0.35, 0.7], device=torch_device)[
            torch.arange(len(r3_ids), device=torch_device) % 4
        ].unsqueeze(-1)

        # Off-policy OU + held action state for regime 0.
        r0_n = len(r0_ids)
        r0_action = torch.zeros((r0_n, 12), device=torch_device)
        r0_hold_left = torch.zeros(r0_n, dtype=torch.long, device=torch_device)
        r0_mode = (
            torch.arange(r0_n, device=torch_device) % 3
        )  # 0=OU, 1=Held, 2=NearState
        default_q = torch.tensor(
            env.velocity_task_config.default_joint_position,
            device=torch_device,
            dtype=torch.float32,
        )
        action_scale = torch.tensor(
            env.velocity_task_config.action_scale,
            device=torch_device,
            dtype=torch.float32,
        )
        root_height = float(
            env.velocity_task_config.data["robot"].get("root_height", 0.6)
        )

        def _perturb_offpolicy_worlds(ids: torch.Tensor) -> None:
            """Apply diverse standing/tilted/airborne/velocity resets on regime-0 worlds."""
            n = int(ids.numel())
            if n == 0:
                return
            pose = torch.zeros((n, 7), device=torch_device)
            pose[:, 2] = root_height + torch.empty(n, device=torch_device).uniform_(
                -0.12, 0.22, generator=gen
            )
            # Random roll/pitch up to 0.55 rad and full yaw [-pi, pi].
            roll = torch.empty(n, device=torch_device).uniform_(
                -0.55, 0.55, generator=gen
            )
            pitch = torch.empty(n, device=torch_device).uniform_(
                -0.55, 0.55, generator=gen
            )
            yaw = torch.empty(n, device=torch_device).uniform_(
                -math.pi, math.pi, generator=gen
            )
            cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
            cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
            cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
            pose[:, 3] = sr * cp * cy - cr * sp * sy
            pose[:, 4] = cr * sp * cy + sr * cp * sy
            pose[:, 5] = cr * cp * sy - sr * sp * cy
            pose[:, 6] = cr * cp * cy + sr * sp * sy

            qpos = default_q.unsqueeze(0) + torch.empty(
                (n, 12), device=torch_device
            ).uniform_(-0.55, 0.55, generator=gen)
            qvel = torch.empty((n, 12), device=torch_device).uniform_(
                -3.5, 3.5, generator=gen
            )
            rvel = torch.zeros((n, 6), device=torch_device)
            rvel[:, :3].uniform_(-1.8, 1.8, generator=gen)
            rvel[:, 3:].uniform_(-2.5, 2.5, generator=gen)
            env.robot.set_state(
                env_ids=ids,
                joint_ids=env._policy_joint_ids_for_write(),
                root_pose=pose,
                qpos=qpos,
                target_qpos=qpos,
                qvel=qvel,
                root_velocity=rvel,
                clear_dynamics=True,
            )

        obs, _ = rt.env.reset(seed=seed)
        _perturb_offpolicy_worlds(r0_ids)
        episode_start_next = torch.ones(
            num_worlds, dtype=torch.bool, device=torch_device
        )
        actions = torch.zeros((num_worlds, 12), device=torch_device)

        signals = system.signals | probes.signals
        t0 = time.perf_counter()
        total_valid = 0
        with TrajectoryWriter(
            output / "data",
            signals,
            _FRAME_DT,
            generation={
                "robot": "anymal_c",
                "num_worlds": num_worlds,
                "frames_per_world": frames_per_world,
                "seed": seed,
                "regimes": [
                    "offpolicy_drops_smooth_held_nearstate",
                    "random_ppo_gaussian",
                    "early_mid_teacher_noisy",
                    "final_teacher_noisy",
                ],
            },
        ) as writer:
            num_shards = (frames_per_world + shard_frames - 1) // shard_frames
            for shard_idx in range(num_shards):
                cur_frames = min(
                    shard_frames, frames_per_world - shard_idx * shard_frames
                )
                buf_frames: dict[str, list[torch.Tensor]] = {k: [] for k in signals}
                buf_ep_start: list[torch.Tensor] = []
                buf_valid: list[torch.Tensor] = []

                for step_i in range(cur_frames):
                    global_step = shard_idx * shard_frames + step_i
                    # Clone zero-copy Warp state & probe features BEFORE stepping.
                    state = backend.state_0
                    pre_state = {
                        k: v.clone() for k, v in binding.read_state(state).items()
                    }
                    pre_contacts = {
                        k: v.clone() for k, v in sensor.update(state, None).items()
                    }

                    # Regime 0: OU smooth / held / near-state commands.
                    r0_q = env.robot.body_data.qpos[r0_ids][:, env.policy_joint_ids]
                    # Mode 0: OU smooth noise
                    ou_mask = r0_mode == 0
                    r0_action[ou_mask] = (
                        0.88 * r0_action[ou_mask]
                        + 0.48
                        * torch.randn(
                            (int(ou_mask.sum()), 12), generator=gen, device=torch_device
                        )
                    ).clamp(-2.5, 2.5)
                    # Mode 1: Held commands (5..30 frames)
                    held_mask = r0_mode == 1
                    r0_hold_left -= 1
                    refresh = held_mask & (r0_hold_left <= 0)
                    if bool(refresh.any()):
                        n_ref = int(refresh.sum())
                        r0_action[refresh] = torch.empty(
                            (n_ref, 12), device=torch_device
                        ).uniform_(-2.0, 2.0, generator=gen)
                        r0_hold_left[refresh] = torch.randint(
                            5, 31, (n_ref,), generator=gen, device=torch_device
                        )
                    # Mode 2: Near-state perturbations around current joint_q
                    near_mask = r0_mode == 2
                    target_near = r0_q[near_mask] + torch.empty(
                        (int(near_mask.sum()), 12), device=torch_device
                    ).uniform_(-0.6, 0.6, generator=gen)
                    r0_action[near_mask] = (
                        (target_near - default_q) / action_scale
                    ).clamp(-2.5, 2.5)
                    actions[r0_ids] = r0_action

                    # Regime 1: Pure Gaussian PPO actions.
                    actions[r1_ids] = (
                        torch.randn(
                            (len(r1_ids), 12), generator=gen, device=torch_device
                        )
                        * r1_stds
                    )

                    # Regimes 2 & 3: Teacher checkpoints + exploration noise.
                    act_early = infer_policy_action(
                        policy_early, obs, device=torch_device, num_envs=num_worlds
                    )
                    act_mid = infer_policy_action(
                        policy_mid, obs, device=torch_device, num_envs=num_worlds
                    )
                    act_final = infer_policy_action(
                        policy_final, obs, device=torch_device, num_envs=num_worlds
                    )
                    actions[r2_early_ids] = (
                        act_early[r2_early_ids]
                        + torch.randn(
                            (len(r2_early_ids), 12), generator=gen, device=torch_device
                        )
                        * r2_early_stds
                    )
                    actions[r2_mid_ids] = (
                        act_mid[r2_mid_ids]
                        + torch.randn(
                            (len(r2_mid_ids), 12), generator=gen, device=torch_device
                        )
                        * r2_mid_stds
                    )
                    actions[r3_ids] = (
                        act_final[r3_ids]
                        + torch.randn(
                            (len(r3_ids), 12), generator=gen, device=torch_device
                        )
                        * r3_stds
                    )

                    obs, _, terminated, truncated, _ = rt.env.step(
                        convert_policy_action_for_env(rt.env, actions)
                    )
                    applied_control = {
                        k: v.clone()
                        for k, v in binding.read_control(backend.control).items()
                    }
                    done = (
                        torch.as_tensor(
                            terminated, device=torch_device, dtype=torch.bool
                        )
                        | torch.as_tensor(
                            truncated, device=torch_device, dtype=torch.bool
                        )
                    ).reshape(num_worlds)

                    # Periodically re-drop regime-0 worlds every 128 steps to cover
                    # diverse falls/impacts/recoveries even when not terminating.
                    forced_reset = torch.zeros(
                        num_worlds, dtype=torch.bool, device=torch_device
                    )
                    if (global_step + 1) % 128 == 0:
                        forced_reset[r0_ids] = True
                    r0_reset_ids = r0_ids[done[r0_ids] | forced_reset[r0_ids]]
                    if r0_reset_ids.numel() > 0:
                        _perturb_offpolicy_worlds(r0_reset_ids)
                        done = done | forced_reset

                    frame_data = pre_state | applied_control | pre_contacts
                    for k in signals:
                        buf_frames[k].append(frame_data[k])
                    buf_ep_start.append(episode_start_next.clone())
                    valid_step = ~done
                    buf_valid.append(valid_step)
                    total_valid += int(valid_step.sum().item())
                    episode_start_next = done.clone()

                writer.write(
                    {k: torch.stack(v, dim=1) for k, v in buf_frames.items()},
                    torch.stack(buf_ep_start, dim=1),
                    torch.stack(buf_valid, dim=1),
                    continues=shard_idx > 0,
                )
        wall_s = time.perf_counter() - t0
        del sensor, backend, model
    finally:
        rt.close()

    report = {
        "num_worlds": num_worlds,
        "frames_per_world": frames_per_world,
        "total_frames": num_worlds * frames_per_world,
        "total_valid_frames": total_valid,
        "valid_fraction": round(total_valid / max(num_worlds * frames_per_world, 1), 4),
        "collect_wall_s": round(wall_s, 2),
        "untrained_checkpoint": str((output / "untrained.pt").resolve()),
        "dataset_dir": str((output / "data").resolve()),
        "runtime": runtime_info(torch_device),
    }
    write_report(output / "collect_report.json", report)
    print(
        f"[anymal-collect] {total_valid:,}/{num_worlds * frames_per_world:,} valid frames "
        f"({report['valid_fraction']*100:.1f}%) in {wall_s:.1f}s",
        flush=True,
    )
    return report


def train_probes_dynamics(
    output: Path,
    *,
    updates: int = 8000,
    batch_size: int = 512,
    window_length: int = 16,
    noise: float = 0.1,
    learning_rate: float = 2e-3,
    compile_loss: bool = True,
    eval_every: int = 1000,
    device: str = "cuda:0",
    seed: int = 100,
) -> dict[str, Any]:
    """Train the ANYmal-C ContactInputProbes FlashNeRD model on collected shards."""
    from newton_neural.data import TrajectoryDataset, TrajectoryWindows
    from newton_neural.evaluation import rollout_error
    from newton_neural.models import NeRDBase
    from newton_neural.training import LossOneStep, create_optimizer

    if updates <= 0:
        raise ValueError("updates must be positive")
    torch_device = torch.device(device)
    dataset = TrajectoryDataset(output / "data")
    if not dataset.generation.get("complete"):
        raise ValueError("Training requires a complete TrajectoryDataset recording")
    train_end, test_start = split_worlds(dataset.world_count)
    model = NeRDBase.load(output / "untrained.pt", device=device).train()
    model.metadata["test_world_start"] = test_start

    train_windows = TrajectoryWindows(
        dataset, length=window_length, device=device, worlds=slice(train_end)
    )
    val_windows = TrajectoryWindows(
        dataset,
        length=window_length,
        device=device,
        worlds=slice(train_end, test_start),
    )
    test_windows = TrajectoryWindows(
        dataset, length=64, device=device, worlds=slice(test_start, dataset.world_count)
    )
    if not len(train_windows):
        raise ValueError("No valid training windows found in dataset")
    eff_batch = min(batch_size, len(train_windows))
    torch.manual_seed(seed)
    model.fit_normalization(islice(train_windows.loader(eff_batch), 128))

    loss_func = LossOneStep(noise=noise)
    if compile_loss and torch_device.type == "cuda":
        loss_func.compile()
    optimizer = create_optimizer(model, lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates)

    best_nrmse = math.inf
    checkpoint = output / "model.pt"
    pending = output / "model.pending.pt"
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for update, batch in enumerate(
        islice(train_windows.loader(eff_batch, epochs=None), updates),
        start=1,
    ):
        optimizer.zero_grad()
        loss = loss_func(model, batch)
        loss.backward()
        optimizer.step()
        schedule.step()
        if update % eval_every and update != updates:
            continue
        train_loss = float(loss.detach())
        model.eval()
        val_metrics = rollout_error(
            model, val_windows, horizons=(1, 16), rollout_count=512, compile=False
        )
        nrmse16 = float(val_metrics[16].nrmse)
        if not math.isfinite(train_loss) or not math.isfinite(nrmse16):
            raise RuntimeError(f"Dynamics training diverged at update {update}")
        history.append(
            {
                "update": update,
                "train_loss": train_loss,
                "val_h1": asdict(val_metrics[1]),
                "val_h16": asdict(val_metrics[16]),
            }
        )
        if nrmse16 < best_nrmse:
            model.save(pending)
            best_nrmse = nrmse16
        model.train()
        print(
            f"[anymal-dynamics] update={update}/{updates} loss={train_loss:.5f} "
            f"val_nrmse@1={val_metrics[1].nrmse:.4f} val_nrmse@16={nrmse16:.4f}",
            flush=True,
        )

    pending.replace(checkpoint)
    wall_s = time.perf_counter() - t0
    best_model = NeRDBase.load(checkpoint, device=device).eval()
    test_metrics = rollout_error(
        best_model, test_windows, horizons=(1, 16, 64), rollout_count=512, compile=False
    )
    report = {
        "updates": updates,
        "batch_size": eff_batch,
        "window_length": window_length,
        "noise": noise,
        "learning_rate": learning_rate,
        "train_windows": len(train_windows),
        "val_windows": len(val_windows),
        "test_windows": len(test_windows),
        "best_val_nrmse_16": best_nrmse,
        "test_open_loop": {str(h): asdict(m) for h, m in test_metrics.items()},
        "train_wall_s": round(wall_s, 2),
        "checkpoint": str(checkpoint.resolve()),
        "history": history,
        "runtime": runtime_info(torch_device),
    }
    write_report(output / "dynamics_train_report.json", report)
    print(
        f"[anymal-dynamics] done in {wall_s:.1f}s | test NRMSE "
        f"@1={test_metrics[1].nrmse:.4f} @16={test_metrics[16].nrmse:.4f} "
        f"@64={test_metrics[64].nrmse:.4f}",
        flush=True,
    )
    return report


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


def train_neural_ppo_and_eval_transfer(
    output: Path,
    *,
    dynamics_checkpoint: Path,
    precision: str = "fp16",
    iterations: int = 500,
    num_envs: int = 4096,
    eval_episodes: int = 256,
    device: str = "cuda:0",
    seed: int = 42,
) -> dict[str, Any]:
    """Train ANYmal-C PPO from scratch in SolverNeRD and evaluate zero-shot in DexUni."""
    discover_task_packages()
    execute_init_hooks()
    torch_device = torch.device(device)
    output.mkdir(parents=True, exist_ok=True)
    _, neu_ppo_path = _write_neural_configs(
        output / "cfg",
        dynamics_checkpoint,
        precision=precision,
        outer_cuda_graph=True,
        compile_model=True,
        seed=seed,
        iterations=iterations,
        num_envs=num_envs,
    )
    _, dex_ppo_path = _write_dexuni_configs(
        output / "cfg", seed=seed, iterations=1, num_envs=min(eval_episodes, 256)
    )
    ppo_cfg = yaml.safe_load(neu_ppo_path.read_text())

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
        trainer = _make_trainer(rt, ppo_cfg, output)
        trainer.algorithm.bind_schedule(total_updates=iterations)
        _sync_device(torch_device)
        t0 = time.perf_counter()
        for update in range(1, iterations + 1):
            trainer._collect_rollout()
            batch = trainer.buffer.get(flatten=False)
            losses = trainer.algorithm.update(batch)
            trainer.num_updates += 1
            if update % 50 == 0 or update == iterations:
                mean_r = float(batch["reward"].mean())
                print(
                    f"[neural-ppo-{precision}] update={update}/{iterations} "
                    f"mean_step_reward={mean_r:.4f} loss={_summarize_loss(losses):.4f}",
                    flush=True,
                )
        _sync_device(torch_device)
        train_wall_s = time.perf_counter() - t0
        policy_ckpt = output / f"neural_ppo_{precision}_update_{iterations:04d}.pt"
        trainer.save_checkpoint(policy_ckpt)
    finally:
        rt.close()

    in_model_eval = evaluate_policy_locomotion(
        neu_ppo_path,
        policy_ckpt,
        num_envs=min(eval_episodes, 256),
        num_episodes=eval_episodes,
        device=device,
        seed=seed + 1000,
    )
    dexuni_transfer_eval = evaluate_policy_locomotion(
        dex_ppo_path,
        policy_ckpt,
        num_envs=min(eval_episodes, 256),
        num_episodes=eval_episodes,
        device=device,
        seed=seed + 1000,
    )
    report = {
        "precision": precision,
        "iterations": iterations,
        "num_envs": num_envs,
        "seed": seed,
        "train_wall_s": round(train_wall_s, 2),
        "policy_checkpoint": str(policy_ckpt.resolve()),
        "dynamics_checkpoint": str(dynamics_checkpoint.resolve()),
        "in_model_eval": in_model_eval,
        "dexuni_zero_shot_eval": dexuni_transfer_eval,
        "runtime": runtime_info(torch_device),
    }
    write_report(output / f"transfer_report_{precision}.json", report)
    print(
        f"[neural-ppo-{precision}] train={train_wall_s:.1f}s | "
        f"in-model survival={in_model_eval['survived_full_horizon']}/{in_model_eval['num_episodes']} "
        f"ret={in_model_eval['mean_return']:.2f} | "
        f"DexUni ZERO-SHOT survival={dexuni_transfer_eval['survived_full_horizon']}/{dexuni_transfer_eval['num_episodes']} "
        f"({dexuni_transfer_eval['survival_rate']*100:.1f}%) "
        f"mean_len={dexuni_transfer_eval['mean_episode_length']:.1f} "
        f"ep_lin_err={dexuni_transfer_eval.get('mean_episode_mean_linear_velocity_error', float('nan')):.3f} "
        f"ret={dexuni_transfer_eval['mean_return']:.2f}",
        flush=True,
    )
    return report
