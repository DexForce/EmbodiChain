# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Phase 3 ANYmal-C ContactInputProbes data collection, dynamics fit, and PPO transfer."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any

import torch
import yaml

from embodichain.extensions.solvers.physics.newton_neural.provider import (
    _physics_fingerprint,
)
from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.learning.rl.evaluation import (
    convert_policy_action_for_env,
    infer_policy_action,
)
from embodichain.learning.rl.train import build_gym_policy_runtime

from ._anymal_bench import _FRAME_DT
from ._anymal_eval import (
    _load_policy_weights,
    _make_trainer,
    _summarize_loss,
    _sync_device,
    _write_dexuni_configs,
    _write_neural_configs,
    evaluate_policy_locomotion,
    run_teacher_playback_gate,
)
from ._artifacts import runtime_info, write_report
from ._train import fit_flash_nerd

__all__ = [
    "collect_broad_probes_dataset",
    "evaluate_policy_locomotion",
    "run_teacher_playback_gate",
    "train_dexuni_teacher",
    "train_neural_ppo_and_eval_transfer",
    "train_probes_dynamics",
]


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
        checkpoint_save_s = 0.0
        for update in range(1, iterations + 1):
            trainer._collect_rollout()
            batch = trainer.buffer.get(flatten=False)
            losses = trainer.algorithm.update(batch)
            trainer.num_updates += 1
            if update in save_set:
                _sync_device(torch_device)
                save_t0 = time.perf_counter()
                ckpt = output / f"teacher_update_{update:04d}.pt"
                trainer.save_checkpoint(ckpt)
                saved_paths[str(update)] = str(ckpt.resolve())
                checkpoint_save_s += time.perf_counter() - save_t0
            if update % 50 == 0 or update == iterations:
                mean_r = float(batch["reward"].mean())
                print(
                    f"[dexuni-teacher] update={update}/{iterations} "
                    f"mean_step_reward={mean_r:.4f} loss={_summarize_loss(losses):.4f}",
                    flush=True,
                )
        _sync_device(torch_device)
        train_wall_s = (time.perf_counter() - t0) - checkpoint_save_s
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
        "checkpoint_save_s": round(checkpoint_save_s, 3),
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
    if num_worlds < 12 or num_worlds % 4 != 0:
        raise ValueError(
            "num_worlds must be at least 12 and divisible by 4 so train, "
            "validation, and test splits each receive all four regimes"
        )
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

        policy_early = deepcopy(rt.policy).to(torch_device)
        policy_mid = deepcopy(rt.policy).to(torch_device)
        policy_final = deepcopy(rt.policy).to(torch_device)
        _load_policy_weights(policy_early, early_ckpt, torch_device)
        _load_policy_weights(policy_mid, mid_ckpt, torch_device)
        _load_policy_weights(policy_final, final_ckpt, torch_device)

        world_ids = torch.arange(num_worlds, device=torch_device, dtype=torch.long)
        r0_ids = world_ids[world_ids % 4 == 0]
        r1_ids = world_ids[world_ids % 4 == 1]
        r2_early_ids = world_ids[world_ids % 8 == 2]
        r2_mid_ids = world_ids[world_ids % 8 == 6]
        r3_ids = world_ids[world_ids % 4 == 3]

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

        r0_n = len(r0_ids)
        r0_action = torch.zeros((r0_n, 12), device=torch_device)
        r0_hold_left = torch.zeros(r0_n, dtype=torch.long, device=torch_device)
        r0_mode = torch.arange(r0_n, device=torch_device) % 3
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
                    state = backend.state_0
                    pre_state = {
                        k: v.clone() for k, v in binding.read_state(state).items()
                    }
                    pre_contacts = {
                        k: v.clone() for k, v in sensor.update(state, None).items()
                    }

                    r0_q = env.robot.body_data.qpos[r0_ids][:, env.policy_joint_ids]
                    ou_mask = r0_mode == 0
                    r0_action[ou_mask] = (
                        0.88 * r0_action[ou_mask]
                        + 0.48
                        * torch.randn(
                            (int(ou_mask.sum()), 12), generator=gen, device=torch_device
                        )
                    ).clamp(-2.5, 2.5)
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
                    near_mask = r0_mode == 2
                    target_near = r0_q[near_mask] + torch.empty(
                        (int(near_mask.sum()), 12), device=torch_device
                    ).uniform_(-0.6, 0.6, generator=gen)
                    r0_action[near_mask] = (
                        (target_near - default_q) / action_scale
                    ).clamp(-2.5, 2.5)
                    actions[r0_ids] = r0_action

                    actions[r1_ids] = (
                        torch.randn(
                            (len(r1_ids), 12), generator=gen, device=torch_device
                        )
                        * r1_stds
                    )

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
    report = fit_flash_nerd(
        output,
        device=device,
        updates=updates,
        batch_size=batch_size,
        seed=seed,
        window_length=window_length,
        noise=noise,
        learning_rate=learning_rate,
        compile_loss=compile_loss,
        eval_every=eval_every,
        val_horizons=(1, 16),
        val_rollout_count=512,
        test_horizons=(1, 16, 64),
        test_rollout_count=512,
        split_group_size=4,
        log_prefix="anymal-dynamics",
    )
    write_report(output / "dynamics_train_report.json", report)
    test_ol = report["test_open_loop"]
    print(
        f"[anymal-dynamics] done in {report['train_wall_s']:.1f}s | test NRMSE "
        f"@1={test_ol['1']['nrmse']:.4f} @16={test_ol['16']['nrmse']:.4f} "
        f"@64={test_ol['64']['nrmse']:.4f}",
        flush=True,
    )
    return report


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
        save_t0 = time.perf_counter()
        policy_ckpt = output / f"neural_ppo_{precision}_update_{iterations:04d}.pt"
        trainer.save_checkpoint(policy_ckpt)
        checkpoint_save_s = time.perf_counter() - save_t0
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
        "checkpoint_save_s": round(checkpoint_save_s, 3),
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
