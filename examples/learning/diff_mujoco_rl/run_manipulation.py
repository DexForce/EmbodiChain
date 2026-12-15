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
"""Run a single manipulation benchmark with fixed validation and held-out episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from embodichain.learning.rl.normalization import RunningObservationNormalizer

from .core import runner
from .supermimic.supermimic_algo import (
    SuperMimicActor,
    SuperMimicTrainCfg,
    train_supermimic,
)
from .tasks.panda_pin import PandaPin
from .tasks.table_lift import TableLift

__all__ = ["main"]
VAL = 610034
TEST = 710035
STEPS = 4194304
N = 512
K = 8


def _order_contacts(env: TableLift | PandaPin) -> None:
    """Opt in only on the dense, rigid models used here."""
    from mujoco_warp._src import constraint, types

    if not hasattr(constraint, "_order_dense_contacts"):
        raise RuntimeError(
            "The isolated contact overlay is missing. See the DiffMuJoCo README."
        )
    if env.adjoint._mw.is_sparse or env.adjoint._forward_graph is not None:
        raise RuntimeError(
            "Contact ordering requires dense constraints before graph capture."
        )
    env.adjoint._mw.opt.deterministic = int(
        types.DeterminismType.CONSTRAINT | types.DeterminismType.ATOMICS
    )


def _put(path: Path, data: dict) -> None:
    """Publish complete records atomically."""
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(path)


@torch.no_grad()
def _evaluate(
    ev: TableLift | PandaPin,
    p: torch.nn.Module,
    norm: Any,
    seed: int,
    path: Path,
    *,
    world_model: bool = False,
) -> dict:
    """Use unchanged blind table or randomized pin resets. Check all substeps for pin penetration."""
    obs, _ = ev.reset(seed=seed)
    init = ev._phys_state.cpu().numpy().copy()
    if len(np.unique(init, axis=0)) != ev.num_envs:
        raise RuntimeError("Duplicate evaluation initial states")
    if isinstance(ev, TableLift) and ev.curriculum_steps:
        raise ValueError("Evaluation must start at the table")
    was_training = p.training
    p.eval()
    try:
        traj = []
        for _ in range(ev.max_episode_steps):
            if world_model:
                a = p(obs)
            else:
                x = norm.normalize(obs) if norm is not None else obs
                td = TensorDict({"obs": x}, batch_size=[len(x)], device=ev.device)
                a = p.get_action(td, deterministic=True)["action"]
            obs, r, term, tr, i = ev.step(a.clamp(-1, 1))
            traj.append(
                torch.stack(
                    [
                        i[m].float()
                        for m in (
                            "near",
                            "lifted",
                            "reached",
                            "success",
                            "height",
                            "finite",
                        )
                    ]
                    + [
                        r,
                        i.get("peak_um", torch.zeros_like(r)),
                        i.get("error_mm", torch.zeros_like(r)),
                    ],
                    1,
                )
            )
    finally:
        p.train(was_training)
    a = torch.stack(traj).cpu().numpy()
    if not (np.isfinite(a).all() and a[:, :, 5].min() == 1 and tr.all()):
        raise RuntimeError("Incomplete or non-finite evaluation")
    window = 8 if ev.robot == "pin" else ev.hz // 2
    hits = int(a[-1, :, 3].sum())
    pos = int(a[-window:, :, 1:3].all((0, 2)).sum())
    if not 0 <= hits <= pos <= ev.num_envs:
        raise RuntimeError("Strict successes must satisfy the position criterion")
    np.savez_compressed(path, initial=init, trace=a)
    res = dict(
        n=ev.num_envs,
        eval_return=float(a[:, :, 6].sum(0).mean()),
        eval_success=hits / ev.num_envs,
        hits=hits,
        position=pos,
        reached=int(a[:, :, 2].any(0).sum()),
        contact=int(a[:, :, 0].any(0).sum()),
        end_mm=float(a[-1, :, 4].mean() * 1000),
        sha=hashlib.sha256(init.tobytes()).hexdigest(),
    )
    if ev.robot == "pin":
        res.update(
            penalty_count=int((a[-1, :, 7] > 57).sum()),
            max_pen_um=float(a[:, :, 7].max()),
            lateral_mm=float(a[-1, :, 8].mean()),
        )
    return res


def _train(
    env: TableLift | PandaPin,
    ev: TableLift | PandaPin,
    algo: str,
    seed: int,
    root: Path,
    steps: int = STEPS,
    intervals: int = K,
    ordered_contacts: bool = False,
) -> None:
    """Keep final actors apart from validation and test snapshots."""
    tag = f"{env.robot}_{algo}_{seed}"
    out = root / tag
    out.mkdir(exist_ok=False, parents=True)
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    np.random.seed(seed)
    env.reset(seed=seed)
    test = []
    rows = []
    it = steps // intervals
    base = dict(
        task=env.robot,
        algo=algo,
        seed=seed,
        budget=steps,
        worlds=env.num_envs,
        ordered_contacts=ordered_contacts,
    )
    if isinstance(env, TableLift):
        base["lift_reward"] = env.lift_reward
    print("TRAIN", tag, base, flush=True)

    def snapshot(p, norm, name):
        path = out / (name + ".pt")
        torch.save(
            dict(
                **base,
                actor=p.state_dict(),
                norm=norm.state_dict() if norm else None,
                index=len(rows),
            ),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)

    def final(p, norm):
        snapshot(p, norm, "final")
        r = _evaluate(
            ev, p, norm, TEST, out / "test.npz", world_model=algo == "supermimic"
        )
        test.append(r)

    def score(p, norm=None):
        j = len(rows)
        r = _evaluate(
            ev, p, norm, VAL, out / f"val{j}.npz", world_model=algo == "supermimic"
        )
        snapshot(p, norm, f"val{j}")
        metrics = dict(
            **base,
            steps=j * it,
            wall=time.monotonic() - t0,
            active=time.monotonic() - t0,
            counted=env.interactions,
            reset_counts=env.counts.tolist() if isinstance(env, TableLift) else [],
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            **r,
        )
        if metrics["counted"] != metrics["steps"]:
            raise RuntimeError(f"Unexpected training step count: {metrics}")
        rows.append(metrics)
        _put(out / f"val{j}.json", metrics)
        print("VALID", tag, metrics, flush=True)
        if j == intervals and algo == "supermimic":
            final(p, norm)
        return r

    if algo == "supermimic":
        cfg = SuperMimicTrainCfg(
            total_steps=steps,
            eval_interval_steps=it,
            collect_steps_per_iter=16,
            wm_window=6,
            horizon=16,
            wm_batch_size=256,
            wm_updates_per_iter=8,
            wm_hidden=(256, 256),
            policy_hidden=(128, 64),
            critic_hidden=(128, 64),
            policy_batch_size=256,
            policy_updates_per_iter=2,
            buffer_steps=512,
            seed=seed,
            use_bf16=False,
        )
        _, records, _ = train_supermimic(
            env, score, cfg, log_fn=lambda r: print("WM", tag, r, flush=True)
        )
    else:
        cfg = runner.BenchConfig(
            task_name=env.robot,
            algo=algo,
            num_envs=env.num_envs,
            eval_envs=ev.num_envs,
            seed=seed,
            total_steps=steps,
            eval_interval_steps=it,
            hidden=(128, 64),
            horizon=16,
            ppo_horizon=16,
            shac_critic_epochs=4,
            out_dir=str(out),
        )

        def callback(e, p, *, obs_normalizer=None, seed=0):
            if e is not ev:
                raise RuntimeError("Expected the evaluation environment")
            return score(p, obs_normalizer)

        records = runner.run_benchmark(
            lambda n, prec, sd: env if sd == seed else ev,
            cfg,
            evaluation_callback=callback,
            checkpoint_callback=final,
        )["records"]
    if not (
        len(rows) == intervals + 1
        and len(test) == 1
        and records[-1]["env_steps"] == steps
    ):
        raise RuntimeError("Incomplete training budget or evaluation schedule")
    if len({r["sha"] for r in rows}) != 1 or test[0]["sha"] == rows[0]["sha"]:
        raise RuntimeError("Validation or held-out resets were inconsistent")
    _put(
        out / "complete.json",
        dict(
            **base,
            elapsed=time.monotonic() - t0,
            active=time.monotonic() - t0,
            records=records,
            test=test[0],
            validations=rows,
        ),
    )
    print("DONE", tag, test, flush=True)


def _replay(
    env: TableLift | PandaPin,
    data: dict[str, Any],
    output: Path,
    method: str,
    ordered_contacts: bool,
) -> None:
    """Evaluate a saved actor and its observation statistics without collecting updates."""
    if (data["task"], data["algo"]) != (env.robot, method):
        raise ValueError("Checkpoint task or method does not match the requested run")
    if data.get("ordered_contacts", ordered_contacts) != ordered_contacts:
        raise ValueError("Replay with the contact ordering used for training")
    if method == "supermimic":
        policy = SuperMimicActor(
            env.obs_dim, env.action_dim, hidden=(128, 64), use_bf16=False
        ).to(env.device)
    elif method == "apg":
        policy = runner.build_actor_only(
            env.obs_dim, env.action_dim, env.device, hidden=(128, 64)
        )
    else:
        policy = runner.build_actor_critic(
            env.obs_dim,
            env.action_dim,
            env.device,
            hidden=(128, 64),
            actor_obs_norm=method == "ppo",
            critic_obs_norm=method == "ppo",
        )
    policy.load_state_dict(data["actor"])
    norm = None
    if data["norm"] is not None:
        norm = RunningObservationNormalizer(env.obs_dim, env.device)
        norm.load_state_dict(data["norm"])
    output.mkdir(exist_ok=False, parents=True)
    result = _evaluate(
        env, policy, norm, TEST, output / "test.npz", world_model=method == "supermimic"
    )
    _put(output / "replay.json", result)
    print("REPLAY", env.robot, method, result, flush=True)


def main() -> None:
    """Launch one job per process. A fresh output directory protects previous runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("panda", "openarm", "pin"), required=True)
    parser.add_argument(
        "--method", choices=("apg", "ppo", "shac", "supermimic"), required=True
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help="Evaluate a final actor on held-out resets in a new output directory.",
    )
    parser.add_argument(
        "--lift-reward",
        choices=("contact", "legacy"),
        help="Lift reward for training (default: contact). Replay reads the saved variant.",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, default=Path("outputs/manipulation"))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--intervals", type=int, default=K)
    parser.add_argument("--num-envs", type=int, default=N)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument(
        "--ordered-contacts",
        action="store_true",
        help="Require the isolated MuJoCo Warp overlay for contact repeatability.",
    )
    args = parser.parse_args()
    if min(
        args.num_envs, args.eval_envs, args.steps, args.intervals
    ) <= 0 or args.steps % (16 * args.num_envs * args.intervals):
        parser.error(
            "Each interval must contain a positive whole number of 16-step rollouts"
        )
    if args.task == "pin" and args.lift_reward is not None:
        parser.error("--lift-reward only applies to the two lift tasks")
    if args.replay is not None:
        data = torch.load(args.replay, map_location="cpu", weights_only=True)
        reward = data.get("lift_reward", "legacy")
        if args.lift_reward is not None and args.lift_reward != reward:
            parser.error("Replay must use the saved lift reward")
        ev = (
            PandaPin(args.eval_envs)
            if args.task == "pin"
            else TableLift(args.task, args.eval_envs, lift_reward=reward)
        )
        try:
            if args.ordered_contacts:
                _order_contacts(ev)
            _replay(ev, data, args.out, args.method, args.ordered_contacts)
        finally:
            ev.close()
        return
    if args.task == "pin":
        train_env = PandaPin(args.num_envs, seed=args.seed)
        evaluation = PandaPin(args.eval_envs)
    else:
        reward = args.lift_reward or "contact"
        train_env = TableLift(
            args.task,
            args.num_envs,
            seed=args.seed,
            curriculum_steps=args.steps,
            lift_reward=reward,
        )
        evaluation = TableLift(args.task, args.eval_envs, lift_reward=reward)
    try:
        if args.ordered_contacts:
            for env in (train_env, evaluation):
                _order_contacts(env)
        _train(
            train_env,
            evaluation,
            args.method,
            args.seed,
            args.out,
            args.steps,
            args.intervals,
            args.ordered_contacts,
        )
    finally:
        train_env.close()
        evaluation.close()


if __name__ == "__main__":
    main()
