# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Check a frozen actor's first-action derivatives by replaying the same state.

The two objectives are discounted reward and reward plus the terminal value.
The latter is the short-horizon training objective on uninterrupted windows.
All replays use policy means. No training hooks or optimizer steps are applied.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .return_metrics import compare_directions


def _window(
    env: Any,
    state: tuple[tuple[Tensor, ...], dict[str, Any]],
    policy: nn.Module,
    normalize: Callable[[Tensor], Tensor],
    offset: Tensor,
    horizon: int,
    gamma: float,
) -> dict[str, Tensor]:
    """Perturb the initial action only. Let later actions respond to the new state."""
    tensors, meta = state
    obs = env.restore_checkpoint_state(tuple(t.clone() for t in tensors), meta)
    rewards = offset.new_zeros(len(offset))
    active = torch.ones_like(rewards, dtype=torch.bool)
    valid = active.clone()
    contacts = []
    for t in range(horizon):
        action = policy.actor(normalize(obs))
        if not t:
            action = action + offset
        obs, reward, term, trunc, info = env.step(action)
        rewards = rewards + gamma**t * reward
        active = active & ~(term | trunc)
        valid = valid & info["adjoint_valid"]
        # This records the final substep only. A count cannot identify contact pairs.
        contacts.append((env._last_con_out[..., 16].detach() > 1e-4).sum(-1))
    value = policy.critic(normalize(obs)).squeeze(-1)
    return {
        "objective": torch.stack((rewards, rewards + gamma**horizon * value)),
        "completed": active,
        "valid": valid,
        "contacts": torch.stack(contacts, dim=1),
    }


def _directions(gradient: Tensor, seed: int) -> Tensor:
    """Scale each scene's directions to unit RMS, keeping zero gradients at zero."""
    rms = gradient.double().square().mean(dim=-1, keepdim=True).sqrt()
    unit = torch.where(torch.isfinite(rms) & (rms > 0), gradient / rms, 0.0)
    gen = torch.Generator(device=gradient.device).manual_seed(seed)
    signs = torch.empty_like(gradient[0]).bernoulli_(0.5, generator=gen) * 2 - 1
    return torch.cat((unit.to(gradient.dtype), signs.unsqueeze(0)))


def _trials(epsilons: tuple[float, ...]) -> Iterator[tuple[int, float]]:
    # One independent unperturbed rollout per objective, then symmetric pairs.
    yield -1, 0.0
    yield -1, 0.0
    for scale in epsilons:
        for direction in range(3):
            yield direction, scale
            yield direction, -scale


@torch.enable_grad()
def probe_window(
    env: Any,
    state: tuple[tuple[Tensor, ...], dict[str, Any]],
    policy: nn.Module,
    normalize: Callable[[Tensor], Tensor],
    *,
    horizon: int,
    seed: int,
    gamma: float = 0.99,
    epsilons: tuple[float, ...] = (0.0005, 0.002, 0.020),
) -> dict[str, Tensor]:
    """Replay both objectives and three action directions from one checkpoint.

    Args:
        env: Vectorized locomotion environment with independent scenes.
        state: Snapshot including generator and command states.
        policy: Frozen actor and critic, both accepting externally normalized input.
        normalize: Checkpoint-specific fixed observation transformation.
        horizon: Number of control steps in each rollout.
        seed: Local seed for a random sign direction shared across objectives.
        gamma: Reward discount per control step.
        epsilons: Positive magnitudes in the raw actor output coordinates.

    Returns:
        Per-scene objectives, derivatives and replay masks. Use only uninterrupted
        rows with valid adjoints and finite values for directional comparisons.
    """
    if horizon < 1 or not 0 < gamma <= 1 or not epsilons:
        raise ValueError("Expected positive horizon, discount and perturbations.")
    if any(not np.isfinite(e) or e <= 0 for e in epsilons):
        raise ValueError("Perturbation magnitudes must be finite and positive.")
    zeros = torch.zeros((env.num_envs, env.action_dim), device=env.device)
    gradients = []
    rows = []
    trials = list(_trials(epsilons))

    def observe(delta: Tensor) -> Tensor:
        # Use the same differentiable forward path for both sides of each difference.
        result = _window(env, state, policy, normalize, delta, horizon, gamma)
        rows.append({k: v.detach() for k, v in result.items()})
        return result["objective"]

    for index in range(2):
        delta = zeros.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(observe(delta)[index].sum(), delta)
        gradients.append(g.detach())
    gradient = torch.stack(gradients)
    directions = _directions(gradient, seed)
    for which, scale in trials[2:]:
        observe((scale * directions[which]).requires_grad_(True))
    return {
        "gradient": gradient,
        "directions": directions,
        "trials": torch.tensor(trials, dtype=torch.float64),
        **{key: torch.stack([row[key] for row in rows]) for key in rows[0]},
    }


@torch.no_grad()
def _start(
    env: Any,
    policy: nn.Module,
    normalize: Callable[[Tensor], Tensor],
    seed: int,
    steps: int,
) -> tuple[tuple[tuple[Tensor, ...], dict[str, Any]], Tensor]:
    obs, _ = env.reset(seed=seed)
    reset = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(steps):
        obs, _, term, trunc, _ = env.step(policy.actor(normalize(obs)))
        reset |= term | trunc
    tensors, meta = env.capture_checkpoint_state()
    return (tuple(t.clone() for t in tensors), meta), reset


def _probe_task(args: argparse.Namespace) -> None:
    from ..envs.env import IsaacVelocityDiffEnv
    from ..runners.checkpoints import load_portable_policy, replay_reward

    device = torch.device(args.device)
    env = IsaacVelocityDiffEnv(
        args.task,
        num_envs=args.scenes,
        seed=args.seed,
        device=device,
        precision_mode="fp32_refined",
        deterministic=True,
        use_forward_cuda_graph=False,
        enable_dr=True,
        enable_obs_noise=False,
        enable_push=False,
        enable_physics_dr=False,
        reward_mode="diff_smooth_v2",
        eval_mode=True,
        force_branchless_step=True,
    )
    try:
        if env._diff_actuator is not None:
            raise ValueError("The return probe supports implicit-PD tasks only.")
        for index, path in enumerate(args.checkpoints):
            ckpt, policy, norm = load_portable_policy(path, device)
            if (
                ckpt["task_id"] != args.task
                or ckpt["method"] not in ("cg_shac", "cg_nablapo")
                or ckpt["joint_names"] != list(env.joint_names)
                or ckpt["action_scale"] != float(env.spec.action_scale)
                or ckpt["action_clip"] != float(env.spec.action_clip)
                or norm is None
                or not isinstance(policy.actor_obs_normalizer, nn.Identity)
                or not isinstance(policy.critic_obs_normalizer, nn.Identity)
                or replay_reward(
                    ckpt, None if ckpt.get("reward_mode") else args.reward_mode
                )
                != "diff_smooth_v2"
            ):
                raise ValueError(
                    f"Expected a matching v1.1 actor-critic checkpoint: {path}"
                )
            policy.requires_grad_(False)
            state, reset = _start(env, policy, norm.normalize, args.seed, args.steps)
            for horizon in (2, 16):
                rows = probe_window(
                    env, state, policy, norm.normalize, horizon=horizon, seed=args.seed
                )
                dest = args.out / f"policy{index}_h{horizon}.npz"
                data = {key: x.cpu().numpy() for key, x in rows.items()}
                comparisons = compare_directions(data)
                with dest.open("xb") as stream:
                    np.savez_compressed(
                        stream,
                        checkpoint=str(path),
                        method=ckpt["method"],
                        task=args.task,
                        training_seed=ckpt["seed"],
                        env_steps=ckpt["env_steps"],
                        scene_seed=args.seed,
                        initial_steps=args.steps,
                        horizon=horizon,
                        reset=reset.cpu().numpy(),
                        **data,
                    )
                with dest.with_suffix(".json").open("x", encoding="utf-8") as stream:
                    json.dump(comparisons, stream, indent=2)
                print(f"Saved {dest}", flush=True)
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scenes", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=65731)
    parser.add_argument(
        "--reward-mode",
        choices=["diff_smooth_v2"],
        help="Required for unlabelled legacy checkpoints",
    )
    args = parser.parse_args()
    if args.scenes < 1 or args.steps < 0:
        parser.error("Use at least one scene and nonnegative initial steps.")
    args.out.mkdir(parents=True, exist_ok=False)
    _probe_task(args)


if __name__ == "__main__":
    main()
