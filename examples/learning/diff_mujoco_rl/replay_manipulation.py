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
"""Replay one frozen rigid manipulation policy on its original seed-11 holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ._manipulation_protocol import (
    _COUNT,
    _SEED,
    _PROTOCOLS,
    _release_mask,
    _shared_parts,
    _verify_holdout,
)
from . import run_gradient_study as study
from . import run_native_cable as native
from .replay_seed11 import _environment as _standard_environment, _restore
from .run_manipulation import _evaluate, _order_contacts, _put
from .run_rigid_comparison import _STEPS

__all__ = ["replay"]

_TIMED = ("pin", "forge_nut")
_METHODS = ("apg", "shac", "ppo")
_CUBE_XML = Path(__file__).parent / "configs/native_lift/panda_cube_firm_sat.xml"


def _load(task: str, method: str, checkpoint: Path) -> dict[str, Any]:
    if task not in _PROTOCOLS or method not in _METHODS:
        raise ValueError(f"Unsupported rigid replay: {task}/{method}")
    stream, horizon, variant, _ = _PROTOCOLS[task]
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = dict(
        task="native_cube" if task == "cube" else task,
        method=method,
        seed=_SEED,
        holdout=stream,
        steps=_STEPS,
        at_step=_STEPS,
    )
    if task == "cube":
        expected.update(
            algo=method,
            eval_steps=horizon,
            eval_envs=_COUNT,
            actor_tanh=False,
            cube_drive=variant,
            model_sha=hashlib.sha256(_CUBE_XML.read_bytes()).hexdigest(),
            capture_training=False,
            validation=native._VALIDATION,
        )
    else:
        expected.update(
            algorithm=method,
            variant=variant,
            training_episode_steps=250 if task == "forge_gear" else horizon,
            ordered_contacts=True,
            study_control="c0" if task in _TIMED else None,
            controller="c0" if task == "forge_gear" else None,
            seat_study="compensated" if task == "forge_nut" else None,
            seat_width_um=25.0 if task == "forge_nut" else None,
            nut_brake="off",
        )
        for flag in (
            "brake",
            "impulse",
            "credit",
            "release",
            "transfer",
            "stable",
            "seat",
            "feedback",
        ):
            expected["gear_" + flag] = task == "forge_gear"
    for key, value in expected.items():
        if key not in data or data[key] != value:
            raise ValueError(f"Expected {key}={value!r}, got {data.get(key)!r}")
    if (data["norm"] is None) != (method == "ppo"):
        raise ValueError("Unexpected observation normalization layout")
    for state in (data["actor"], data["norm"] or {}):
        if any(
            torch.is_tensor(v) and not torch.isfinite(v).all() for v in state.values()
        ):
            raise ValueError("Non-finite policy or normalization statistics")
    return data


def _policy(env: Any, data: dict[str, Any]) -> tuple[torch.nn.Module, Any]:
    if data["task"] != "native_cube":
        return _restore(env, data)
    # The native cube takes absolute targets from an unbounded mean. An
    # extra tanh layer has no weights, so load_state_dict alone cannot detect it.
    runner = study.runner
    args = env.obs_dim, env.action_dim, env.device
    hidden = tuple(data["hidden"])
    if data["method"] == "apg":
        policy = runner.build_actor_only(*args, hidden=hidden, actor_tanh=False)
    else:
        internal = data["method"] == "ppo"
        policy = runner.build_actor_critic(
            *args,
            hidden=hidden,
            actor_tanh=False,
            actor_obs_norm=internal,
            critic_obs_norm=internal,
        )
    policy.load_state_dict(data["actor"])
    norm = None
    if data["norm"] is not None:
        norm = runner.RunningObservationNormalizer(env.obs_dim, env.device)
        norm.load_state_dict(data["norm"])
    return policy.eval(), norm


def _gear_options(data: dict[str, Any]) -> dict[str, Any]:
    # Both nominal and opening evaluations omit the training-only stable solver.
    return dict(
        controller=data["controller"],
        brake=data["gear_brake"],
        impulse=data["gear_impulse"],
        credit=data["gear_credit"],
        release=data["gear_release"],
        transfer=data["gear_transfer"],
        seat=data["gear_seat"],
        soft_feedback=data["gear_feedback"],
    )


def _environment(task: str, data: dict[str, Any]) -> Any:
    if task == "cube":
        from .tasks.native_cube import NativeCubeEnv

        return NativeCubeEnv(
            _COUNT,
            model_path=_CUBE_XML,
            seed=native._VALIDATION,
            training=False,
            drive_profile="legacy_resolve",
        )
    if task == "forge_gear":
        from .tasks.precision_assembly import PrecisionGear

        return PrecisionGear(_COUNT, **_gear_options(data))
    timed = task in _TIMED
    if not timed and task not in study.CAD:
        return _standard_environment(data)
    return study._paired_assembly(
        task,
        _COUNT,
        _SEED,
        0,
        refinement=True,
        guarded=timed,
        timed=timed,
        coordinated=timed,
        study_control=data["study_control"],
    )


def _motion(env: Any, folder: Path, **extra: Any) -> None:
    model = env.mj_model
    goal = getattr(env, "goal", None)
    _put(
        folder / "motion.json",
        dict(
            body=[model.body(i).name for i in range(model.nbody)],
            goal=goal.cpu().tolist() if torch.is_tensor(goal) else None,
            **extra,
        ),
    )


def _recorded(
    env: Any, policy: torch.nn.Module, norm: Any, stream: int, path: Path
) -> dict[str, Any]:
    """Record commands and pre-action poses without advancing a second time."""
    step = env.step
    poses, actions = [], []

    def record(action: torch.Tensor) -> tuple:
        poses.append(env._phys_state[:, : env.nq].detach().clone())
        actions.append(action.detach().clone())
        return step(action)

    env.step = record
    try:
        result = _evaluate(env, policy, norm, stream, path)
    finally:
        env.step = step
    folder = path.parent / "replay"
    folder.mkdir()
    qpos = torch.stack(poses).cpu().numpy()
    action = torch.stack(actions).cpu().numpy()
    # Keep the transition convention of the existing films for paired tasks.
    with np.load(path, allow_pickle=False) as trace:
        if "qpos" in trace:
            np.savez_compressed(folder / "pre.npz", qpos=qpos)
            qpos = trace["qpos"]
            if not np.array_equal(action, trace["actions"]):
                raise ValueError("Mismatched recorded controls")
    np.savez_compressed(folder / "poses.npz", qpos=qpos, action=action)
    _motion(env, folder)
    return result


def _cube_motion(path: Path) -> None:
    folder = path.parent / "replay"
    folder.mkdir()
    with np.load(path, allow_pickle=False) as trace:
        qpos = trace["state"][:, :, :16]
        valid = trace["valid"]
        before = np.concatenate(
            (trace["initial_state"][None, :, :16], qpos[:-1]), axis=0
        )
        before[~valid] = 0
        np.savez_compressed(folder / "pre.npz", qpos=before, valid=valid)
        np.savez_compressed(folder / "poses.npz", qpos=qpos, goal=trace["initial_goal"])


def _release(data: dict[str, Any], out: Path) -> dict[str, Any]:
    """Run the separate 250-step policy and 100-step open-finger assessment."""
    from . import evaluate_gear_release as gear

    torch.manual_seed(data["seed"])
    env = gear._EvaluationGear(_COUNT, **_gear_options(data))
    poses, actions = [], []
    targets = None
    step = env.step
    opening = gear.release_gear
    release_dir = out / "release"

    def record(action: torch.Tensor) -> tuple:
        actions.append(action.detach().clone())
        result = step(action)
        poses.append(env._phys_state[:, : env.nq].detach().clone())
        return result

    def capture(scene: Any, ctrl: torch.Tensor) -> dict[str, torch.Tensor]:
        nonlocal targets
        trace = opening(scene, ctrl)
        # The finer step-size check uses another solver and identical controls.
        if scene is env:
            states = trace["states"]
            if len(poses) != 250 or not torch.equal(states[0], poses[-1]):
                raise ValueError("Discontinuous gear release")
            poses.extend(states[1:].unbind(0))
            targets = trace["ctrl"]
        return trace

    try:
        _order_contacts(env)
        env.step = record
        # Evaluation owns both opening runs. Capture only its nominal trajectory
        # in this isolated process and restore the function even on failure.
        gear.release_gear = capture
        summary = gear._assess(env, data, release_dir, refine=True)
        if len(poses) != 350 or len(actions) != 250:
            raise ValueError("Incomplete gear controls or release")
        if targets is None or targets.shape != (100, _COUNT, 9):
            raise ValueError("Missing opening targets")
        folder = out / "replay"
        folder.mkdir()
        qpos = torch.stack(poses).cpu().numpy()
        with np.load(release_dir / "seat.npz", allow_pickle=False) as seat:
            before = np.concatenate(
                (seat["initial"][None, :, : env.nq], qpos[:-1]), axis=0
            )
        np.savez_compressed(
            folder / "pre.npz", qpos=before, control=targets.cpu().numpy()
        )
        np.savez_compressed(
            folder / "poses.npz", qpos=qpos, action=torch.stack(actions).cpu().numpy()
        )
        _put(release_dir / "seat.json", summary)
        _motion(env, out / "replay", verified=summary)
        return summary
    finally:
        gear.release_gear = opening
        env.step = step
        env.close()


def _score(
    task: str, path: Path, result: dict[str, Any], *, release_dir: Path | None = None
) -> tuple[str, str, int]:
    """Validate first-episode outcomes and preserve the original task-specific gate."""
    _, horizon, _, _ = _PROTOCOLS[task]
    with np.load(path, allow_pickle=False) as archive:
        _verify_holdout(task, archive, result["sha"])
        if task == "cube":
            metric = "ever"
            criterion = "First episode, any valid step with distance < 0.05 m and cube z > 0.04 m"
            valid = archive["valid"]
            if valid.shape != (horizon, _COUNT):
                raise ValueError("Incomplete cube trajectory")
            passed = (
                valid & (archive["distance"] < 0.05) & (archive["mean_z"] > 0.04)
            ).any(0)
            if not np.array_equal(passed, archive["ever_hit"]):
                raise ValueError("Cube event mismatch")
            hits = result["hits"]
        else:
            trace = archive["trace"]
            if trace.shape != (horizon, _COUNT, 9) or not np.isfinite(trace).all():
                raise ValueError("Incomplete or non-finite assembly trajectory")
            passed = trace[-1, :, 3].astype(bool)
            hits = result["hits"]
            result["strict"] = result.get("opposed_hits", hits)
            if int(passed.sum()) != hits:
                raise ValueError("Terminal task success mismatch")
            metric = "strict"
            criterion = "Terminal success after 8 consecutive seated, aligned, gripped steps and peak penetration < 800 um"
            if task in study.INSERTIONS:
                result.update(
                    xy_um=result["lateral_mm"] * 1000,
                    xy_p95_um=float(np.percentile(trace[-1, :, 8] * 1000, 95)),
                    pen_p95_um=float(np.percentile(trace[-1, :, 7], 95)),
                )
            if task in _TIMED:
                pin = task == "pin"
                result.update(study._timed_metrics(archive, pin))
                metric = "timeout"
                criterion = (
                    "Factory shaft-base XY error < 2.5 mm and relative z < 1 mm on control step 149 of 150"
                    if pin
                    else "Factory nut XY error < 2.5 mm, relative z < 0.375 pitch and yaw < 0 on control step 449 of 600"
                )
                passed = archive["isaac_valid"][148 if pin else 448].astype(bool)
                hits = result["isaac_timeout"]
            elif task == "forge_pin":
                loads = archive["load_limit_n"]
                passed &= (loads[..., 0] <= loads[..., 1]).all(0)
                metric, hits = "safe", result["safe_hits"]
                criterion = "Terminal eight-step seated, aligned two-sided grip, peak penetration <= 57 um and no overload"
            elif task == "forge_gear":
                folder = (
                    release_dir if release_dir is not None else path.parent / "release"
                )
                passed = _release_mask(folder, archive["initial"])
                metric, hits = (
                    "safe350",
                    json.loads((folder / "seat.json").read_text())["safe350"],
                )
                criterion = (
                    "Within load limits on steps 1-250, valid grip and seat on 143-250, "
                    "safe release through 350 with separation, alignment, support and rest in the final 320 ms"
                )
            elif task in ("openarm", "sheet"):
                window = 25 if task == "openarm" else 15
                opposed = archive["grasp"][-window:, :, 2].astype(bool)
                passed = (opposed & trace[-window:, :, 1:3].all(2)).all(0)
                metric, hits = "opposed", result["opposed_hits"]
                criterion = f"Opposed loaded contacts, lift and goal throughout the final {window} controls"
            elif task == "disassemble":
                criterion = (
                    "Final eight steps above or at removal travel with alignment, grip and "
                    "peak penetration < 800 um. Carry target attainment is reported separately."
                )
            elif task == "nist":
                shared = _shared_parts(archive["part"])
                hits = int(passed[shared].sum())
                result.update(shared_hits=hits, shared_n=int(shared.sum()))
                passed &= shared
                metric = "strict_shared"
                criterion += " on round and rectangular parts of all sizes and nut16 (nine shared parts)"
    if passed.shape != (_COUNT,) or int(passed.sum()) != hits:
        raise ValueError("Replay count disagrees with trajectory")
    return metric, criterion, int(hits)


@torch.no_grad()
def replay(task: str, method: str, checkpoint: Path, out: Path) -> dict[str, Any]:
    """Evaluate one full-budget checkpoint in a fresh GPU process.

    Args:
        task: A supported rigid manipulation task.
        method: APG, SHAC or same-engine PPO, in lowercase.
        checkpoint: Frozen final policy including its normalization state.
        out: Output directory with no existing replay or completion record.

    Returns:
        The complete replay record with the primary metric and raw evaluator results.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    data = _load(task, method, checkpoint)
    stream, horizon, variant, _ = _PROTOCOLS[task]
    path = out / "test.npz"
    complete = out / "complete.json"
    if any(p.exists() for p in (path, complete, out / "replay", out / "release")):
        raise FileExistsError(f"Existing replay in {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(_SEED)
    np.random.seed(_SEED)
    torch.set_float32_matmul_precision("highest")
    if task != "cube":
        torch.use_deterministic_algorithms(True)
    env = _environment(task, data)
    try:
        if env.num_envs != _COUNT or env.max_episode_steps != horizon:
            raise RuntimeError("Evaluation batch or horizon mismatch")
        if task != "cube":
            _order_contacts(env)
            if data["seat_study"] == "compensated":
                env.enable_position_carry()
        policy, norm = _policy(env, data)
        if task == "cube":
            result = native._evaluate(env, policy, norm, stream, horizon, path)
            _cube_motion(path)
        elif task == "forge_gear":
            result = _evaluate(env, policy, norm, stream, path)
        else:
            result = _recorded(env, policy, norm, stream, path)
    finally:
        env.close()
    release = _release(data, out) if task == "forge_gear" else None
    metric, criterion, hits = _score(task, path, result)
    record = dict(
        task=task,
        method=method,
        seed=_SEED,
        steps=data["at_step"],
        holdout=stream,
        eval_envs=_COUNT,
        eval_steps=350 if release else horizon,
        test_steps=horizon,
        variant=variant,
        controller=data.get("controller"),
        seat_study=data.get("seat_study"),
        study_control=data.get("study_control"),
        cube_drive=data.get("cube_drive"),
        source=data.get("source"),
        engine=data.get("engine"),
        replay_engine=os.getenv("STUDY_ENGINE"),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        initial_sha256=result["sha"],
        metric=metric,
        criterion=criterion,
        hits=hits,
        n=result.get("shared_n", _COUNT),
        rate=hits / result.get("shared_n", _COUNT),
        test=result,
    )
    if release is not None:
        record["release"] = release
    _put(complete, record)
    return record


def main() -> None:
    """Run one isolated frozen evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=_PROTOCOLS, required=True)
    parser.add_argument("--method", choices=_METHODS, required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    print(replay(**vars(parser.parse_args())), flush=True)


if __name__ == "__main__":
    main()
