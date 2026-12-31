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
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import run_gradient_study as study
from . import run_native_cable as native
from .replay_seed11 import _restore
from .run_manipulation import _evaluate, _order_contacts, _put
from .run_rigid_comparison import _STEPS

__all__ = ["replay"]

_COUNT = 256
_SEED = 11
# Original reset stream, control horizon, training variant and digest of the
# 256 initial states (also the goals for cube). The replay generates its own
# states. No archived trajectory or score is an input to the simulation.
_PROTOCOLS = {
    "gear": (
        810036,
        150,
        "original",
        "1fb594d0af26dc589aa032b8a5e42d5131176396dadc547e42550798c4d1c7bd",
    ),
    "nut": (
        2100122,
        450,
        "refined_assembly",
        "1b105fc455ea214eb475f41d4a901bf9cb06451cdc17e60417955e6cd6ee1c3e",
    ),
    "pin": (
        2600122,
        150,
        "coordinated_assembly",
        "58d2132fbfb5bafc5df273e5123760dc10d4300e4821ea821cb552261063b953",
    ),
    "automate": (
        2100122,
        150,
        "refined_assembly",
        "fc0c570a36761d63a3ddb65b64d1d025634a4c4c7e58bd1b2377676a258fe30e",
    ),
    "cube": (
        1500128,
        250,
        "legacy_resolve",
        "1ea0a43aa7785757f87f73e9f97a4b7ddbc2a2757dc35f748edf803a6b29c416",
    ),
}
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
            training_episode_steps=horizon,
            ordered_contacts=True,
            study_control="c0" if task == "pin" else None,
            nut_brake="off",
        )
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


def _environment(task: str) -> Any:
    if task == "cube":
        from .tasks.native_cube import NativeCubeEnv

        return NativeCubeEnv(
            _COUNT,
            model_path=_CUBE_XML,
            seed=native._VALIDATION,
            training=False,
            drive_profile="legacy_resolve",
        )
    if task == "gear":
        return study.CADAssembly(task, _COUNT, variant="original")
    timed = task == "pin"
    return study._paired_assembly(
        task,
        _COUNT,
        _SEED,
        0,
        refinement=True,
        guarded=timed,
        timed=timed,
        coordinated=timed,
        study_control="c0" if timed else None,
    )


def _gear(
    env: Any, policy: torch.nn.Module, norm: Any, stream: int, path: Path
) -> dict[str, Any]:
    """Record the pre-action pose and applied action used in the original films."""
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
    target = path.parent / "replay" / "poses.npz"
    target.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        target,
        qpos=torch.stack(poses).cpu().numpy(),
        action=torch.stack(actions).cpu().numpy(),
    )
    return result


def _score(task: str, path: Path, result: dict[str, Any]) -> tuple[str, str, int]:
    """Validate first-episode outcomes and preserve the original task-specific gate."""
    _, horizon, _, initial_sha = _PROTOCOLS[task]
    with np.load(path, allow_pickle=False) as archive:
        if task == "cube":
            digest = native._digest(archive)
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
            digest = hashlib.sha256(archive["initial"].tobytes()).hexdigest()
            trace = archive["trace"]
            if trace.shape != (horizon, _COUNT, 9) or not np.isfinite(trace).all():
                raise ValueError("Incomplete or non-finite assembly trajectory")
            passed = trace[-1, :, 3].astype(bool)
            result["strict"] = hits = result["hits"]
            if int(passed.sum()) != hits:
                raise ValueError("Terminal task success mismatch")
            metric = "strict"
            criterion = "Terminal success after 8 consecutive seated, aligned, gripped steps and peak penetration < 800 um"
            if task == "pin":
                result.update(study._timed_metrics(archive, True))
                result.update(
                    xy_um=result["lateral_mm"] * 1000,
                    xy_p95_um=float(np.percentile(trace[-1, :, 8] * 1000, 95)),
                    pen_p95_um=float(np.percentile(trace[-1, :, 7], 95)),
                )
                metric = "timeout"
                criterion = "Factory shaft-base XY error < 2.5 mm and relative z < 1 mm on control step 149 of 150"
                passed = archive["isaac_valid"][148].astype(bool)
                hits = result["isaac_timeout"]
    if digest != initial_sha or result["sha"] != digest:
        raise ValueError(f"Initial-state digest mismatch for {task}: {digest}")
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
    if any(p.exists() for p in (path, complete, out / "replay/poses.npz")):
        raise FileExistsError(f"Existing replay in {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(_SEED)
    np.random.seed(_SEED)
    torch.set_float32_matmul_precision("highest")
    if task != "cube":
        torch.use_deterministic_algorithms(True)
    env = _environment(task)
    try:
        if env.num_envs != _COUNT or env.max_episode_steps != horizon:
            raise RuntimeError("Evaluation batch or horizon mismatch")
        if task != "cube":
            _order_contacts(env)
        policy, norm = _policy(env, data)
        if task == "cube":
            result = native._evaluate(env, policy, norm, stream, horizon, path)
        elif task == "gear":
            result = _gear(env, policy, norm, stream, path)
        else:
            result = _evaluate(env, policy, norm, stream, path)
    finally:
        env.close()
    metric, criterion, hits = _score(task, path, result)
    record = dict(
        task=task,
        method=method,
        seed=_SEED,
        steps=data["at_step"],
        holdout=stream,
        eval_envs=_COUNT,
        eval_steps=horizon,
        variant=variant,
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
        rate=hits / _COUNT,
        test=result,
    )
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
