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
"""Controlled continuation study starting from one seed-11 RSL-RL snapshot."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from .core.continuation import window_return, limit_policy_change, choose_step
from .run_native_cable import _digest, _initial

__all__ = ["main"]

_ASSETS = Path(__file__).resolve().parent / "configs/native_lift"


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def _timer() -> float:
    torch.cuda.synchronize()
    return time.monotonic()


def main() -> None:
    """Continue one frozen starting checkpoint and emit first-rollout fingerprints."""
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["cube", "cable"])
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("method", choices=["apg", "cut", "ppo"])
    ap.add_argument("--updates", type=int, default=50)
    ap.add_argument("--time-of", type=Path)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--cpucheck", action="store_true")
    ap.add_argument("--protect", action="store_true")
    ap.add_argument("--validation-stream", type=int, default=1900200)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--h", type=int, default=24)
    ap.add_argument(
        "--variant", choices=("base", "tail", "trust", "both"), default="both"
    )
    ap.add_argument("--kl", type=float, default=0.001)
    ap.add_argument("--anchor", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--ppo-lr", type=float, default=0.0001)
    ap.add_argument("--retain-opt", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument(
        "--paired-step",
        action="store_true",
        help="Calibrate the sign on three paired training rollouts every ten updates.",
    )
    a = ap.parse_args()
    if a.paired_step and not a.protect:
        raise ValueError("Paired steps require validation protection")
    cube = a.task == "cube"

    drive = "legacy_resolve" if cube else None
    apg = a.method != "ppo"
    dev = "cpu" if a.cpucheck else "cuda:0"
    torch.manual_seed(11)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    cfg = yaml.safe_load(
        (_ASSETS / f"continuation_{a.task}.yaml")
        .read_text()
        .replace("!!python/tuple", "")
    )
    cfg["multi_gpu"] = None
    n = a.n
    H = a.h
    cfg["num_steps_per_env"] = H
    cfg["algorithm"]["learning_rate"] = a.ppo_lr
    if a.n <= 0 or a.updates <= 0 or (a.time_of and a.method != "ppo"):
        raise ValueError("Invalid counts or time comparison method")
    assert H in (24, 48, 64) and cfg["seed"] == 11 and cfg["algorithm"]["gamma"] == 0.98
    td = lambda x: TensorDict({"policy": x}, batch_size=[x.shape[0]], device=dev)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=True)
    assert ck["iter"] >= 0
    alg = PPO.construct_algorithm(
        td(torch.zeros(n, 36 if cube else 69, device=dev)),
        SimpleNamespace(num_envs=n, num_actions=8),
        cfg,
        dev,
    )
    alg.load(ck, None if a.retain_opt else dict(actor=True, critic=True), True)
    critic = alg.critic
    tail = a.variant in ("tail", "both")
    trust = a.variant in ("trust", "both")
    if apg:
        critic.requires_grad_(False).eval()
    if a.deterministic and not (a.probe and apg):
        raise ValueError("Deterministic path only allowed during probes")
    model = alg.actor
    q = td(torch.randn(n, 36 if cube else 69, device=dev))
    with torch.no_grad():
        state = ck["actor_state_dict"]
        obs = q["policy"]
        if "obs_normalizer._mean" in state:
            obs = (obs - state["obs_normalizer._mean"]) / (
                state["obs_normalizer._std"] + 0.01
            )
        for layer in (0, 2, 4, 6):
            obs = torch.nn.functional.linear(
                obs, state[f"mlp.{layer}.weight"], state[f"mlp.{layer}.bias"]
            )
            if layer != 6:
                obs = torch.nn.functional.elu(obs)
        torch.testing.assert_close(model(q), obs, atol=1e-6, rtol=1e-6)
    if a.cpucheck:
        print("CPUCK", ck["iter"], getattr(alg, "learning_rate"), flush=True)
        return
    if cube:
        from .tasks.native_cube import NativeCubeEnv

        tile = min(n, 512)
        env = NativeCubeEnv(
            tile,
            seed=11,
            model_path=str(_ASSETS / "panda_cube_firm_sat.xml"),
            drive_profile=drive,
            training=True,
            ablation="no_transfer" if a.method == "cut" else "full",
        )
        if n > tile:
            # Split only the deterministic Warp narrowphase workspace. Same RNG,
            # observations, reward, global normalization, and optimizer batch.
            assert n % tile == 0
            env.num_envs = n
            original_step = env.adjoint.step

            def split_step(state, cmd):
                pieces = [
                    original_step(q, c)[0]
                    for q, c in zip(state.split(tile), cmd.split(tile), strict=True)
                ]
                return torch.cat(pieces), None

            env.adjoint.step = split_step
    else:
        from .tasks.native_cable_env import (
            NativeCableEnv,
        )

        tile = min(n, 512)
        env = NativeCableEnv(
            tile,
            seed=11,
            training=True,
            adjoint_cap=32.0 if apg else None,
            ablation="no_coupling" if a.method == "cut" else "full",
        )
        if n > tile:
            assert n % tile == 0
            env.num_envs = n
            arm_step = env.arm.step

            def split_arm(*args):
                return torch.cat(
                    [
                        arm_step(*pieces)
                        for pieces in zip(*(v.split(tile) for v in args), strict=True)
                    ]
                )

            env.arm.step = split_arm
            vtile = min(2048, n)
            if vtile < n:
                assert n % vtile == 0
                vbd_step = env.cable.step

                def split_cable(*args):
                    results = [
                        vbd_step(*pieces)
                        for pieces in zip(*(v.split(vtile) for v in args), strict=True)
                    ]
                    return tuple(torch.cat(row) for row in zip(*results, strict=True))

                env.cable.step = split_cable
    # Original checkpoints advanced their task clock by 24 steps per batch.
    start = (int(ck["iter"]) + 1) * 24
    if not a.probe:
        assert start > 15000
    x, _ = env.reset(seed=11)
    env.common_step = start
    if cube:
        env.penalty_weight.fill_(-0.1)
    else:
        env.gravity[:, 2] = -9.81
        env.action_rate_weight.fill_(-0.1)
    torch.manual_seed(11)
    env._step_count.copy_(
        torch.randint_like(env._step_count, high=env.max_episode_steps)
    )
    model.train()
    # APG holds the starting statistics and variance fixed. The KL monitor
    # then measures the deployed mean mapping as well as the sampled one.
    if apg:
        model.distribution.std_param.requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.999))
    meta = dict(
        task=a.task,
        method=a.method,
        drive=drive,
        seed=11,
        batch=n,
        horizon=H,
        ck=str(a.ckpt),
        iteration=ck["iter"],
        cksha=hashlib.sha256(a.ckpt.read_bytes()).hexdigest(),
        initial_sha=_digest(_initial(env)),
        clock_sha=_sha(env._step_count),
        probe=a.probe,
        paired_step=a.paired_step,
        setup="training clock resumed, fresh episodes, staggered timeouts",
        protect=a.protect,
        validation_stream=a.validation_stream,
        apg_lr=a.lr if apg else None,
        variant=a.variant,
        kl=a.kl,
        anchor=a.anchor,
        retain_opt=a.retain_opt,
        ppo_lr=a.ppo_lr,
    )
    if a.time_of:
        source = json.loads((a.time_of / "done.json").read_text())
        limit = source["seconds"]
        assert source["initial_sha"] == meta["initial_sha"] and not apg
    else:
        limit = None
    a.dest.mkdir(exist_ok=False, parents=True)

    def save(name, v):
        p = a.dest / name
        p.with_suffix(".tmp").write_text(json.dumps(v, indent=2))
        p.with_suffix(".tmp").replace(p)

    save("meta.json", meta)
    if a.protect and (a.probe or not apg or not trust):
        raise ValueError("Development rollback requires a protected APG run")
    if a.protect:
        if cube:
            dev_env = NativeCubeEnv(
                256,
                seed=11,
                training=False,
                model_path=str(_ASSETS / "panda_cube_firm_sat.xml"),
                drive_profile=drive,
            )
        else:
            dev_env = NativeCableEnv(256, seed=11, training=False)

        if a.paired_step:
            # Samples in this batch belong to training. They are separate from
            # the development gate and the held-out paired evaluation.
            count = 128
            # Clone the network before training. Stochastic inference caches
            # nonleaf tensors in the policy distribution.
            candidates = [
                copy.deepcopy(model).eval().requires_grad_(False) for _ in range(3)
            ]
            if cube:
                chooser = NativeCubeEnv(
                    3 * count,
                    seed=11,
                    training=False,
                    model_path=str(_ASSETS / "panda_cube_firm_sat.xml"),
                    drive_profile=drive,
                )
            else:
                chooser = NativeCableEnv(3 * count, seed=11, training=False)

            @torch.no_grad()
            def signed_update(
                block: int, origin: dict, histories: torch.Tensor
            ) -> dict:
                candidates[1].load_state_dict(model.state_dict())
                candidates[2].load_state_dict(model.state_dict())
                candidates[0].load_state_dict(origin)
                for down, oldp in zip(
                    candidates[2].parameters(), candidates[0].parameters(), strict=True
                ):
                    down.copy_(oldp + (oldp - down))
                grid = histories[:: max(1, len(histories) // 8192)]
                distances = []
                for alternative in candidates:
                    distances.append(
                        torch.cat(
                            [
                                kl_parts(
                                    predict(reference, batch),
                                    predict(alternative, batch),
                                )
                                for batch in (grid, anchor_obs)
                            ]
                        )
                    )
                distances = torch.stack(distances)
                allowed = distances.new_tensor([a.anchor, a.anchor / 3] * 2)
                feasible = (distances <= allowed).all(1)
                feasible[0] = True
                # Fixed independent streams for the three arms of each block.
                # All three policy directions see identical physical starts.
                with torch.random.fork_rng(devices=[0]):
                    chooser.reset(seed=1119000 + block)
                    tensors, metadata = chooser.capture_checkpoint_state()
                    paired = tuple(
                        t[:count].repeat(3, *([1] * (t.ndim - 1))) for t in tensors
                    )
                    xx = chooser.restore_checkpoint_state(paired, metadata)
                    assert torch.equal(
                        xx[:count], xx[count : 2 * count]
                    ) and torch.equal(xx[:count], xx[2 * count :])
                    if cube:
                        chooser.penalty_weight.fill_(-0.1)
                    else:
                        chooser.action_rate_weight.fill_(-0.1)
                    initial_digest = _sha(xx)
                    active = torch.ones(3 * count, dtype=torch.bool, device=dev)
                    seen = torch.zeros_like(active)
                    objective = torch.zeros_like(active, dtype=xx.dtype)
                    for tick in range(chooser.max_episode_steps):
                        actions = torch.cat(
                            [
                                predict(p, xs)
                                for p, xs in zip(
                                    candidates, xx.split(count), strict=True
                                )
                            ]
                        )
                        xx, rew, term, trunc, info = chooser.step(actions)
                        objective += 0.98**tick * torch.where(active, rew, 0.0)
                        seen |= active & info["hit"].bool()
                        active &= ~(term | trunc)
                if active.any():
                    raise RuntimeError("Incomplete trial")
                scores = objective.view(3, count)
                selected = choose_step(scores, feasible)
                if selected != 1:
                    model.load_state_dict(candidates[selected].state_dict())
                    opt.state.clear()
                return dict(
                    direction=[0, 1, -1][selected],
                    calibration_means=scores.mean(1).tolist(),
                    calibration_hits=seen.view(3, count).sum(1).tolist(),
                    calibration_hash=initial_digest,
                    calibration_kl=distances.tolist(),
                    calibration_steps=3 * count * chooser.max_episode_steps,
                )

        @torch.no_grad()
        def evaluate_dev():
            # Never evaluate on the policy-training simulator or advance training RNG.
            with torch.random.fork_rng(devices=[0]):
                xx, _ = dev_env.reset(seed=a.validation_stream)
                data_sha = _digest(_initial(dev_env))
                active = torch.ones(256, dtype=torch.bool, device=dev)
                seen = torch.zeros_like(active)
                valid = torch.ones_like(active)
                for _ in range(dev_env.max_episode_steps):
                    xx, _, term0, trunc0, inf = dev_env.step(predict(model, xx))
                    seen |= active & inf["hit"].bool()
                    valid &= ~active | inf["finite"].bool()
                    active &= ~(term0 | trunc0)
                if active.any() or not valid.all():
                    raise RuntimeError("Invalid development trajectory")
                return seen.cpu().numpy(), data_sha

    _timer()
    all_seconds = 0
    maxupdates = a.updates if not limit else 12 * a.updates
    sgrad = torch.zeros(3, device=dev, dtype=torch.int64)

    def clip(g):
        scale = g.abs().amax(1)
        good = scale.isfinite()
        norm = torch.linalg.vector_norm(g, dim=1)
        bad = (~good) | ~norm.isfinite()
        sgrad.add_(torch.stack([good.sum(), (norm > (0.25 / n)).sum(), bad.sum()]))
        factor = (0.25 / n) / norm.clamp_min(0.25 / n)
        return torch.where(bad[:, None], 0.0, g * factor[:, None])

    reference = copy.deepcopy(model).eval().requires_grad_(False) if apg else None

    def predict(net, states):
        return net(
            TensorDict({"policy": states}, batch_size=[states.size(0)], device=dev)
        )

    def kl_parts(left, right):
        d = 0.5 * ((left - right) / model.distribution.std_param.detach()).square()
        return torch.stack([d[:, :7].sum(-1).mean(), d[:, 7].mean()])

    eval_seconds = 0.0
    if a.protect:
        dev_start = _timer()
        start_hit, dev_sha = evaluate_dev()
        eval_seconds += _timer() - dev_start
        approved = (
            copy.deepcopy(model.state_dict()),
            copy.deepcopy(opt.state_dict()),
            start_hit.copy(),
            0,
        )
        np.save(a.dest / "dev_start.npy", start_hit)
        print("DEV_START", int(start_hit.sum()), dev_sha, flush=True)
    anchor_obs = None
    for u in range(maxupdates):
        terminals = []
        truncs = []
        ends = []
        statistics = {}
        x = env.detach_state()
        rr = []
        ds = []
        lg = []
        measure = []
        snap = []
        observations = []
        sgrad.zero_()
        if not cube:
            env.adjoint_counts.zero_()
        if apg:
            opt.zero_grad(set_to_none=True)
        t0 = _timer()
        with torch.set_grad_enabled(apg):
            for t in range(H):
                obs = td(x)
                if apg:
                    observations.append(x.detach())
                    draw = model(obs, stochastic_output=True).detach()
                    if a.deterministic:
                        draw = model.output_mean.detach()
                    mu = model.output_mean
                    cont = draw + (mu - mu.detach())
                    if cube:
                        lg.append(
                            torch.distributions.Normal(
                                mu[:, 7], model.output_std[:, 7], validate_args=False
                            ).log_prob(draw[:, 7])
                        )
                        act = torch.cat((cont[:, :7], draw[:, 7:]), dim=1)
                    else:
                        act = cont
                    act.register_hook(clip)
                else:
                    act = alg.act(obs)
                x, r, term, trunc, info = env.step(act)
                end = term | trunc
                if not apg:
                    alg.process_env_step(td(x), r, end.long(), {"time_outs": trunc})
                ds.append(end)
                if apg:
                    terminals.append(term)
                    truncs.append(trunc)
                    ends.append(info["terminal_observation"])
                rr.append(r)
                if u == 0:
                    snap.append(
                        torch.cat(
                            (act.detach(), r.detach()[:, None], x.detach()), dim=1
                        )
                    )
                measure.append(
                    torch.stack(
                        (
                            end.long().sum(),
                            (info["success"].bool() & end).sum(),
                            info["hit"].sum(),
                            info["finite"].sum(),
                            term.sum(),
                        )
                    )
                )
            if apg:
                rewards = torch.stack(rr)
                tx = torch.cat(observations, dim=0)
                if anchor_obs is None:
                    anchor_obs = tx[:8192].detach().clone()
                if tail:
                    post = torch.cat(ends, dim=0)
                    pred = predict(critic, post).reshape(H, n)
                else:
                    pred = torch.zeros_like(rewards)
                baseline = (
                    predict(critic, tx).reshape(H, n).detach()
                    if cube and tail
                    else torch.zeros_like(rewards)
                )
                lg_tensor = torch.stack(lg) if cube else None
                obj = window_return(
                    rewards,
                    torch.stack(terminals),
                    torch.stack(truncs),
                    pred,
                    0.98,
                    score=lg_tensor,
                    baseline=baseline if cube else None,
                )
                if not obj.isfinite():
                    raise ValueError("Bad loss")
                statistics.update(
                    objective=obj.item(), tail_mean=pred[-1].detach().mean().item()
                )
                (-obj).backward()
                gnorm = torch.nn.utils.clip_grad_norm_(
                    params, 1.0, error_if_nonfinite=True
                )
            else:
                alg.compute_returns(td(x))
        if apg:
            if not a.probe:
                with torch.no_grad():
                    before = [p.detach().clone() for p in params]
                    previous = copy.deepcopy(opt.state_dict()) if trust else None
                    grid = tx[:: max(1, len(tx) // 8192)]
                    refgrid = predict(reference, grid)
                    refanchor = predict(reference, anchor_obs)
                    old = predict(model, grid)
                    opt.step()

                    def divergence():
                        new = predict(model, grid)
                        return torch.cat(
                            [
                                kl_parts(old, new),
                                kl_parts(refgrid, new),
                                kl_parts(refanchor, predict(model, anchor_obs)),
                            ]
                        )

                    if trust:
                        limits = tx.new_tensor(
                            [
                                a.kl,
                                a.kl / 3,
                                a.anchor,
                                a.anchor / 3,
                                a.anchor,
                                a.anchor / 3,
                            ]
                        )
                        factor, dist = limit_policy_change(
                            params, before, divergence, limits, attempts=11
                        )
                        if not factor:
                            opt.load_state_dict(previous)
                    else:
                        factor, dist = 1.0, divergence()
                    statistics.update(scale=factor, kl=dist.tolist())
        elif not a.probe:
            losses = alg.update()
        else:
            alg.storage.clear()
        if a.paired_step and ((u + 1) % 10 == 0 or u + 1 == a.updates):
            torch.save(
                dict(actor_state_dict=model.state_dict(), iter=int(ck["iter"]) + u + 1),
                a.dest / f"proposal_{u+1}.pt",
            )
            statistics.update(signed_update(u + 1, approved[0], tx))
        elapsed = _timer() - t0
        if a.protect and ((u + 1) % 10 == 0 or u + 1 == a.updates):
            dev_start = _timer()
            candidate, dev_id = evaluate_dev()
            if dev_id != dev_sha:
                raise RuntimeError("Validation resets changed")
            np.save(a.dest / f"dev_{u+1}.npy", candidate)
            accepted = int(candidate.sum()) >= int(start_hit.sum()) - 5
            accepted = accepted and statistics.get("direction", 1) != 0
            if accepted:
                approved = (
                    copy.deepcopy(model.state_dict()),
                    copy.deepcopy(opt.state_dict()),
                    candidate.copy(),
                    u + 1,
                )
            else:
                torch.save(
                    {
                        "actor_state_dict": model.state_dict(),
                        "iter": int(ck["iter"]) + u + 1,
                    },
                    a.dest / f"rejected_{u+1}.pt",
                )
                model.load_state_dict(approved[0])
                opt.load_state_dict(approved[1])
                for group in opt.param_groups:
                    group["lr"] *= 0.5
                a.kl *= 0.25
            eval_seconds += _timer() - dev_start
            statistics.update(
                dev_before=int(start_hit.sum()),
                dev_candidate=int(candidate.sum()),
                accepted=accepted,
                dev=int(approved[2].sum()),
                accepted_update=approved[3],
                eval_seconds=eval_seconds,
            )
            print("GATE", u + 1, statistics, flush=True)
        all_seconds += elapsed
        ended, passed, hit, ok, terms = torch.stack(measure).sum(0).tolist()
        if u == 0:
            digest = _sha(torch.stack(snap))
            first = a.dest.parent / "apg" / "meta.json"
            if a.method != "apg" and first.is_file():
                expected = json.loads(first.read_text())
                assert all(
                    meta[k] == expected[k]
                    for k in ("initial_sha", "cksha", "clock_sha", "drive")
                )
                assert expected["first_rollout"] == digest, (
                    digest,
                    expected["first_rollout"],
                )
        if not ok == H * n:
            raise ValueError("Non-finite simulation")
        row = dict(
            update=u + 1,
            steps=(u + 1) * n * H,
            seconds=all_seconds,
            elapsed=elapsed,
            terminated=terms,
            episodes=ended,
            hits=passed,
            hit_frames=hit,
            reward=float(torch.stack(rr).mean().detach()),
            peak_mb=round(torch.cuda.max_memory_allocated() / 2**20, 2),
        )
        if apg:
            row.update(
                grad_norm=float(gnorm),
                action_hook=sgrad.tolist(),
                cable_hook=None if cube else env.adjoint_counts.tolist(),
            )
            if u == 0:
                np.save(
                    a.dest / "first_grad.npy",
                    torch.cat([p.grad.flatten() for p in params]).cpu().numpy(),
                )
        if u == 0:
            meta["first_rollout"] = _sha(torch.stack(snap))
            save("meta.json", meta)
        row.update(statistics)
        if apg and (sgrad[2].item() or (not cube and env.adjoint_counts[2].item())):
            raise ValueError("Nonfinite gradient")
        print("UPDATE", json.dumps(row), flush=True)
        with (a.dest / "updates.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        finished = u + 1 >= a.updates and (limit is None or all_seconds >= limit)
        if (
            (u + 1) % 5 == 0
            or (u + 1) == a.updates
            or (u + 1) in (74, 90)
            or finished
            or u < 2
            or (limit and all_seconds >= limit - 160)
        ):
            if not all(p.isfinite().all() for p in model.parameters()):
                raise ValueError("Nonfinite actor")
            tmp = a.dest / "pending.pt"
            torch.save(
                {
                    "actor_state_dict": model.state_dict(),
                    "iter": int(ck["iter"]) + u + 1,
                    "source": str(a.ckpt),
                    "step": u + 1,
                },
                tmp,
            )
            tmp.replace(a.dest / f"model_{u+1}.pt")
        if finished:
            break
    if not finished:
        raise ValueError("No matched time")
    if a.protect:
        if a.paired_step:
            chooser.close()
        dev_env.close()
    env.close()
    save("done.json", {**meta, **row})


if __name__ == "__main__":
    main()
