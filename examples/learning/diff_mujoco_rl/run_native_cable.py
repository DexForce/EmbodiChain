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

"""Train native cable or rigid cube lifting on equal budgets and compare paired holdouts.

Run this module with --method apg, no_coupling or ppo, then --compare
with the same output root. Only the final checkpoint sees the holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from .tasks.native_cable_env import NativeCableEnv
    from .tasks.native_cube import NativeCubeEnv

__all__ = ["main"]

_METHODS = ("apg", "no_coupling", "ppo")
_CUBE = "native_cube"
_CUBE_METHODS = ("apg", "no_transfer", "ppo")
_CUBE_START = ("state", "goal")
_VALIDATION = 1500100
_HOLDOUT = 1500128
_CAPTURE_HOLDOUT = 1600128
_TASK = "native_cable"
_INITIAL = ("arm_state", "poses", "twists", "wrench", "proxy_pose", "goal", "gravity")
_CONTACT_N = 0.01
_HEIGHT_M = 0.05


def _save(path: Path, data: dict[str, Any]) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    pending.replace(path)


def _initial(env: NativeCableEnv | NativeCubeEnv) -> dict[str, np.ndarray]:
    return {
        f"initial_{name}": getattr(env, name).detach().cpu().numpy().copy()
        for name in (_CUBE_START if env.robot == _CUBE else _INITIAL)
    }


def _digest(data: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in (_CUBE_START if "initial_state" in data else _INITIAL):
        digest.update(data[f"initial_{key}"].tobytes())
    return digest.hexdigest()


def _score(trace: dict[str, np.ndarray]) -> dict[str, Any]:
    """Score only the first episode per row, including its terminal sample.

    A simultaneous bilateral force is a grasp diagnostic. A cable mean
    height above 5 cm is a lift diagnostic. Neither changes success,
    which uses segment six's strict radius on any policy step.
    """
    done = trace["terminated"].astype(bool) | trace["truncated"].astype(bool)
    valid = np.ones_like(done, dtype=bool)
    valid[1:] = ~np.logical_or.accumulate(done[:-1], axis=0)
    if not trace["finite"][valid].all() or any(
        not np.isfinite(x[valid]).all() for x in trace.values()
    ):
        raise RuntimeError("Non-finite trajectory")
    for field in trace.values():
        field[~valid] = 0
    hits = trace["hit"].astype(bool).any(axis=0)
    first = np.where(valid, trace["distance"], np.inf).min(axis=0)
    cube = "state" in trace
    qualified = (trace["distance"] < 0.05) & valid
    if cube:
        qualified &= trace["state"][..., 11] > 0.04
    if not np.array_equal(hits, qualified.any(axis=0)) or not np.array_equal(
        hits, trace["success"].any(axis=0)
    ):
        raise RuntimeError("Task and evaluation hit criteria disagree")
    trace.update(valid=valid, ever_hit=hits)
    extra = {}
    if cube:
        # The cube starts above 4 cm, so count recovery after settling separately.
        lifted = (trace["mean_z"] > 0.04) & valid
        settled = np.logical_or.accumulate((trace["mean_z"] <= 0.04) & valid, axis=0)
        extra["relifted"] = int((settled & lifted).any(0).sum())
    else:
        forces = trace["finger_forces"] > _CONTACT_N
        bilateral = forces.all(axis=-1).any(axis=2)
        lifted = trace["mean_z"] > _HEIGHT_M
        trace["bilateral"] = bilateral
        extra = dict(
            contact=int(forces.any(axis=(0, 2, 3)).sum()),
            bilateral=int(bilateral.any(0).sum()),
            bilateral_lifted=int((bilateral & lifted).any(0).sum()),
        )
    trace["lifted"] = lifted
    return dict(
        episodes=len(hits),
        hits=int(hits.sum()),
        eval_success=float(hits.mean()),
        eval_return=float(trace["reward"].sum(axis=0).mean()),
        terminated=int(trace["terminated"].any(axis=0).sum()),
        truncated=int(trace["truncated"].any(axis=0).sum()),
        mean_steps=float(valid.sum(axis=0).mean()),
        min_distance_m=float(first.mean()),
        nearest_m=float(np.where(valid, trace["nearest"], np.inf).min(axis=0).mean()),
        peak_mean_z_m=float(
            np.where(valid, trace["mean_z"], -np.inf).max(axis=0).mean()
        ),
        lifted=int(lifted.any(axis=0).sum()),
        **extra,
    )


@torch.no_grad()
def _evaluate(
    env: NativeCableEnv | NativeCubeEnv,
    policy: torch.nn.Module,
    normalizer: Any,
    seed: int,
    horizon: int,
    output: Path,
) -> dict[str, Any]:
    from tensordict import TensorDict

    obs, _ = env.reset(seed=seed)
    initial = _initial(env)
    cube = env.robot == _CUBE
    if not cube and not np.allclose(initial["initial_gravity"], [0, 0, -9.81]):
        raise ValueError("Evaluation requires full gravity")
    state = initial["initial_state" if cube else "initial_arm_state"]
    if len(np.unique(state, axis=0)) != env.num_envs:
        raise RuntimeError("Duplicate evaluation resets")
    keys = (
        (
            "state",
            "goal",
            "control",
            "ee",
            "raw",
            "nearest",
            "distance",
            "mean_z",
            "hit",
            "success",
            "finite",
        )
        if cube
        else (
            "arm_state",
            "poses",
            "twists",
            "wrench",
            "proxy_pose",
            "finger_forces",
            "nearest",
            "distance",
            "mean_z",
            "hit",
            "success",
            "finite",
        )
    )
    history = {k: [] for k in (*keys, "actions", "reward", "terminated", "truncated")}
    was_training = policy.training
    policy.eval()
    try:
        for _ in range(horizon):
            x = normalizer.normalize(obs) if normalizer is not None else obs
            td = TensorDict({"obs": x}, batch_size=[env.num_envs], device=env.device)
            action = policy.get_action(td, deterministic=True)["action"]
            obs, reward, term, trunc, info = env.step(action)
            # The next observation may already belong to the next episode.
            # Archive only pre-reset outputs from the environment.
            for key in keys:
                history[key].append(info[key].clone())
            history["actions"].append(action)
            history["reward"].append(reward)
            history["terminated"].append(term)
            history["truncated"].append(trunc)
    finally:
        policy.train(was_training)
    trace = {key: torch.stack(values).cpu().numpy() for key, values in history.items()}
    result = _score(trace)
    if (
        horizon == env.max_episode_steps
        and not (trace["terminated"] | trace["truncated"]).any(axis=0).all()
    ):
        raise RuntimeError("Missing terminal transitions")
    result.update(sha=_digest(initial), stream=seed)
    with output.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **initial, **trace)
    output.with_suffix(".tmp").replace(output)
    return result


def _train(args: argparse.Namespace, folder: Path) -> None:
    from .core import runner
    from .tasks.native_cable_env import NativeCableEnv

    started = time.perf_counter()
    cube = args.cube_model is not None
    task = _CUBE if cube else _TASK
    bounded = args.capture_training or args.bounded_adjoint
    cfg = runner.BenchConfig(
        task_name=task,
        algo=args.method if args.method in ("ppo", "shac") else "apg",
        num_envs=args.num_envs,
        eval_envs=args.eval_envs,
        total_steps=args.steps,
        eval_interval_steps=args.steps // args.intervals,
        horizon=args.horizon,
        segment_length=args.segment_length,
        ppo_horizon=args.horizon,
        ppo_minibatches=min(4, args.num_envs * args.horizon),
        seed=args.seed,
        hidden=(128, 64),
        actor_lr=0.0007 if bounded else 0.002,
        apg_beta1=0.8 if bounded else 0.9,
        action_adjoint_max_norm=0.25 if bounded else 10.0,
        cosine_lr=True,
        actor_tanh=not args.linear_actor,
        freeze_update_norm=True,
        ppo_initial_std=0.32,
        ppo_ent_coef=0.0,
        out_dir=str(folder),
    )
    meta = dict(
        task=task,
        method=args.method,
        algo=cfg.algo,
        seed=args.seed,
        steps=args.steps,
        worlds=args.num_envs,
        eval_envs=args.eval_envs,
        horizon=args.horizon,
        segment_length=args.segment_length,
        eval_steps=args.eval_steps,
        intervals=args.intervals,
        holdout=_CAPTURE_HOLDOUT if args.capture_training else _HOLDOUT,
        capture_training=args.capture_training,
        adjoint_cap=32.0 if bounded and not cube else None,
        actor_tanh=cfg.actor_tanh,
        cube_drive=args.cube_drive if cube else None,
        model_sha=(
            hashlib.sha256(args.cube_model.read_bytes()).hexdigest() if cube else None
        ),
        validation=_VALIDATION,
        evaluation_gravity_z=-9.81,
        contact_threshold_n=None if cube else _CONTACT_N,
        lift_height_m=0.04 if cube else _HEIGHT_M,
        smoke=args.eval_steps < (250 if cube else 150)
        or args.steps < 4_194_304
        or args.eval_envs < 256,
        lr=cfg.actor_lr if cfg.algo in ("apg", "shac") else cfg.ppo_lr,
        action_adjoint_max_norm=(
            cfg.action_adjoint_max_norm if cfg.algo in ("apg", "shac") else None
        ),
        hidden=cfg.hidden,
        ppo_initial_std=cfg.ppo_initial_std if cfg.algo == "ppo" else None,
        source=os.getenv("STUDY_SOURCE"),
        engine=os.getenv("STUDY_ENGINE"),
    )
    _save(folder / "config.json", meta)
    if cube:
        from .tasks.native_cube import NativeCubeEnv

        train = NativeCubeEnv(
            args.num_envs,
            seed=args.seed,
            training=True,
            model_path=args.cube_model,
            drive_profile=args.cube_drive,
            ablation="no_transfer" if args.method == "no_transfer" else "full",
        )
        evaluation = NativeCubeEnv(
            args.eval_envs,
            seed=_VALIDATION,
            training=False,
            model_path=args.cube_model,
            drive_profile=args.cube_drive,
        )
    else:
        train = NativeCableEnv(
            args.num_envs,
            seed=args.seed,
            training=True,
            capture_training=args.capture_training,
            adjoint_cap=meta["adjoint_cap"],
            ablation="no_coupling" if args.method == "no_coupling" else "full",
        )
        evaluation = NativeCableEnv(args.eval_envs, seed=_VALIDATION, training=False)
    duration = 0.0
    clock = 0.0
    rows = []
    update = 0
    gradient = {}

    def assess(
        env: NativeCableEnv | NativeCubeEnv,
        policy: torch.nn.Module,
        *,
        obs_normalizer: Any = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        nonlocal duration, clock
        torch.cuda.synchronize()
        if clock:
            duration += time.perf_counter() - clock
        steps = train.interactions
        if env is not evaluation or steps != len(rows) * cfg.eval_interval_steps:
            raise RuntimeError("Unexpected validation schedule")
        if not rows:
            h = hashlib.sha256()
            for param in policy.actor.state_dict().values():
                h.update(param.detach().cpu().numpy().tobytes())
            meta.update(
                initial_actor=h.hexdigest(), initial_env=_digest(_initial(train))
            )
        name = f"val{len(rows)}"
        result = _evaluate(
            env,
            policy,
            obs_normalizer,
            _VALIDATION,
            args.eval_steps,
            folder / f"{name}.npz",
        )
        result.update(
            steps=steps,
            train_seconds=duration,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        if rows and result["sha"] != rows[0]["sha"]:
            raise RuntimeError("Validation scenes changed across checkpoints")
        rows.append(result)
        _save(folder / f"{name}.json", result)
        checkpoint = dict(
            **meta,
            at_step=steps,
            actor=policy.state_dict(),
            norm=obs_normalizer.state_dict() if obs_normalizer else None,
        )
        torch.save(checkpoint, folder / "actor.tmp")
        (folder / "actor.tmp").replace(folder / f"{name}.pt")
        print("VALIDATION", name, steps, result["hits"], round(duration, 2), flush=True)
        if steps == args.steps:
            torch.save(checkpoint, folder / "actor.tmp")
            (folder / "actor.tmp").replace(folder / "final.pt")
            test = _evaluate(
                env,
                policy,
                obs_normalizer,
                meta["holdout"],
                args.eval_steps,
                folder / "test.npz",
            )
            if test["sha"] == rows[0]["sha"]:
                raise RuntimeError("Repeated validation scenes in holdout")
            meta["test"] = test
            _save(folder / "test.json", test)
        torch.cuda.synchronize()
        clock = time.perf_counter()
        return result

    def gradients(metrics: dict[str, float]) -> None:
        for k, v in metrics.items():
            if k in (
                "grad_norm",
                "objective",
                "learning_rate",
                "skipped_update",
            ) or k.startswith("action_adjoint_"):
                gradient[k] = float(v) if np.isfinite(v) else None

    def after_update(policy: torch.nn.Module, normalizer: Any) -> None:
        nonlocal update
        update += 1
        if train.interactions != update * args.horizon * args.num_envs:
            raise RuntimeError("Interaction count and optimizer updates diverged")
        # These are live post-reset snapshots, separate from episode metrics.
        with torch.no_grad():
            if cube:
                xyz = train.state[:, 9:12]
                snapshot = torch.stack(
                    (
                        train.penalty_weight,
                        xyz[:, 2].mean(),
                        (xyz - train.goal[:, :3]).norm(dim=1).mean(),
                    )
                ).tolist()
            else:
                snapshot = torch.stack(
                    (
                        train.gravity[:, 2].mean(),
                        train.poses[..., 2].mean(),
                        (train.poses[:, 6, :3] - train.goal[:, :3]).norm(dim=1).mean(),
                    )
                ).tolist()
        torch.cuda.synchronize()
        elapsed = duration + time.perf_counter() - clock
        record = dict(
            update=update,
            steps=train.interactions,
            train_seconds=elapsed,
            snapshot_gravity_z=-9.81 if cube else snapshot[0],
            snapshot_mean_z_m=snapshot[1],
            snapshot_distance_m=snapshot[2],
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            **gradient,
        )
        if cube:
            record.update(rate_next=snapshot[0])
        elif bounded:
            count, scaled, invalid = train.adjoint_counts.tolist()
            train.adjoint_counts.zero_()
            record.update(
                vbd_rows=count,
                vbd_scaled=scaled,
                vbd_nonfinite=invalid,
                rate_next=float(train.action_rate_weight),
            )
        gradient.clear()
        with (folder / "updates.jsonl").open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)

    torch.cuda.reset_peak_memory_stats()
    runner.run_benchmark(
        lambda n, prec, sd: train if sd == args.seed else evaluation,
        cfg,
        evaluation_callback=assess,
        gradient_callback=gradients,
        auxiliary_update=after_update,
    )
    if len(rows) != args.intervals + 1 or "test" not in meta:
        raise RuntimeError("Missing final validation or holdout")
    _save(
        folder / "complete.json",
        dict(
            **meta,
            train_seconds=duration,
            wall_seconds=time.perf_counter() - started,
            validations=rows,
        ),
    )
    print("DONE", args.method, meta["test"]["hits"], round(duration, 2), flush=True)


def _paired(a: np.ndarray, b: np.ndarray) -> dict[str, int | float]:
    """Counts and success-rate difference on paired initial scenes."""
    return dict(
        both=int((a & b).sum()),
        apg_only=int((a & ~b).sum()),
        other_only=int((~a & b).sum()),
        neither=int((~a & ~b).sum()),
        delta_pp=float(100 * (a.mean() - b.mean())),
    )


def _compare(out: Path, seed: int, cube: bool = False) -> None:
    task = _CUBE if cube else _TASK
    controls = {}
    scores = {}
    reference = {}
    controls_sha = None
    for method in (_CUBE_METHODS if cube else _METHODS):
        folder = out / f"{task}_{method}_{seed}"
        data = json.loads((folder / "complete.json").read_text())
        if data["task"] != task or data["method"] != method or data["seed"] != seed:
            raise ValueError(f"Run identity mismatch for {folder}")
        paired = {
            key: data[key]
            for key in (
                "worlds",
                "steps",
                "horizon",
                "segment_length",
                "eval_steps",
                "eval_envs",
                "holdout",
                "validation",
                "source",
                "engine",
                "initial_actor",
                "initial_env",
                "smoke",
                "evaluation_gravity_z",
                "contact_threshold_n",
                "lift_height_m",
            )
        }
        paired["capture_training"] = data.get("capture_training", False)
        paired["actor_tanh"] = data.get("actor_tanh", True)
        paired["model_sha"] = data.get("model_sha")
        paired["cube_drive"] = data.get("cube_drive", "authored" if cube else None)
        paired["adjoint_cap"] = data.get("adjoint_cap")
        if data["holdout"] != (
            _CAPTURE_HOLDOUT if paired["capture_training"] else _HOLDOUT
        ):
            raise ValueError("Unexpected native cable evaluation stream")
        if controls and paired != controls:
            raise ValueError(f"Budget, build or initialization differs for {method}")
        controls = paired
        with np.load(folder / "test.npz") as saved:
            sha = _digest(saved)
            hits = saved["ever_hit"].astype(bool)
            if (
                sha != data["test"]["sha"]
                or data["test"]["stream"] != data["holdout"]
                or hits.shape != (data["eval_envs"],)
                or hits.sum() != data["test"]["hits"]
            ):
                raise ValueError(f"Invalid holdout for {method}")
            valid = saved["valid"]
            qualified = (saved["distance"] < 0.05) & valid
            if cube:
                qualified &= saved["state"][..., 11] > 0.04
            if not np.array_equal(hits, qualified.any(axis=0)):
                raise ValueError(f"Hit replay differs for {method}")
            metrics = {"success": hits}
            if cube:
                after = np.logical_or.accumulate(
                    (saved["mean_z"] <= 0.04) & valid, axis=0
                )
                metrics["relifted"] = (saved["lifted"] & after).any(0)
            else:
                metrics.update(
                    bilateral=saved["bilateral"].any(0),
                    lifted=saved["lifted"].any(0),
                    bilateral_lifted=(saved["bilateral"] & saved["lifted"]).any(0),
                )
            if method == "apg":
                controls_sha = sha
                reference = metrics
            elif sha != controls_sha:
                raise ValueError("Holdout initial conditions differ")
            scores[method] = dict(**data["test"], train_seconds=data["train_seconds"])
            if method != "apg":
                scores[method]["apg_vs_method"] = {
                    k: _paired(reference[k], v) for k, v in metrics.items()
                }
    path = out / f"paired_{seed}.json"
    _save(path, dict(**controls, task=task, seed=seed, results=scores))
    print("PAIRED", path, flush=True)


def main() -> None:
    """Run a single algorithm or assemble a CPU-only paired comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=(*_METHODS, "no_transfer", "shac"))
    mode.add_argument("--compare", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cube-model", type=Path, help="Run the rigid task with a converted USD model."
    )
    parser.add_argument(
        "--cube-drive",
        choices=(
            "authored",
            "legacy_resolve",
            "v3_resolve",
            "v3_split",
            "legacy_split",
        ),
        default="authored",
        help="Choose the same drive integration for training and evaluation. Legacy is a separate diagnostic.",
    )
    parser.add_argument(
        "--linear-actor",
        action="store_true",
        help="Do not bound the policy mean with tanh.",
    )
    stability = parser.add_mutually_exclusive_group()
    stability.add_argument(
        "--bounded-adjoint",
        action="store_true",
        help="Use bounded APG adjoints without changing the original reward or curriculum.",
    )
    stability.add_argument(
        "--capture-training",
        action="store_true",
        help="Use capture shaping, a smooth rate schedule and bounded cable adjoints in training",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=4_194_304)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument(
        "--segment-length",
        type=int,
        default=2,
        help="APG or SHAC BPTT window in control steps, independent of the update interval",
    )
    parser.add_argument("--intervals", type=int, default=8)
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="Shorter horizons are for smoke tests only",
    )
    args = parser.parse_args()
    cube = args.cube_model is not None
    if not cube and args.cube_drive != "authored":
        parser.error("--cube-drive requires --cube-model")
    horizon_limit = 250 if cube else 150
    if args.eval_steps is None:
        args.eval_steps = horizon_limit
    if args.compare:
        _compare(args.out, args.seed, cube)
        return
    if (
        min(
            args.num_envs,
            args.steps,
            args.eval_envs,
            args.horizon,
            args.intervals,
            args.eval_steps,
        )
        < 1
        or args.eval_steps > horizon_limit
    ):
        parser.error(
            f"Budgets must be positive and evaluation must be at most {horizon_limit} steps"
        )
    if args.segment_length < 1 or args.horizon % args.segment_length:
        parser.error("The gradient window must divide the rollout length")
    if args.steps % (args.num_envs * args.horizon * args.intervals):
        parser.error("Each validation interval must contain whole updates")
    if args.seed in (_VALIDATION, _HOLDOUT, _CAPTURE_HOLDOUT):
        parser.error("Training and evaluation streams must be distinct")
    if args.method not in ((*_CUBE_METHODS, "shac") if cube else _METHODS) or (
        cube and args.capture_training
    ):
        parser.error("Method or shaping is incompatible with this task")
    if cube and not args.linear_actor:
        parser.error("Absolute joint targets require --linear-actor")
    folder = args.out / f"{_CUBE if cube else _TASK}_{args.method}_{args.seed}"
    folder.mkdir(parents=True, exist_ok=False)
    _train(args, folder)


if __name__ == "__main__":
    main()
