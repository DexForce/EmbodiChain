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

"""Evaluate both training solvers on the official DexUni task and check promotion."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import torch
import yaml

from embodichain.learning.rl.evaluation import evaluate_episodes
from embodichain.learning.rl.policy_evaluation.cli import _load_policy_state_dict
from embodichain.learning.rl.runtime import PolicyRuntime, build_gym_policy_runtime
from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.lab.sim import SimulationManager

from ._anymal import _TASK
from ._artifacts import runtime_info, write_report

_TRACKING = ("linear_velocity_error", "yaw_rate_error")
_SEEDS = {42, 43, 44}


def evaluate_runtime(
    runtime: PolicyRuntime, *, episodes: int, seed: int
) -> dict[str, float]:
    worlds = runtime.env.num_envs
    sums = {name: torch.zeros(worlds, device=runtime.device) for name in _TRACKING}
    counts = torch.zeros(worlds, device=runtime.device)

    def accumulate(info: dict[str, Any]) -> None:
        counts.add_(1)
        metrics = info["metrics"]
        for name in _TRACKING:
            sums[name].add_(metrics[name])
        done = info.get("terminal_env_ids")
        if done is None:
            return
        info["metrics"] = {
            **metrics,
            **{name: sums[name] / counts.clamp_min(1) for name in _TRACKING},
            "failure": info["fail"],
        }
        for value in sums.values():
            value.index_fill_(0, done, 0)
        counts.index_fill_(0, done, 0)

    metrics = evaluate_episodes(
        policy=runtime.policy,
        env=runtime.env,
        device=runtime.device,
        num_episodes=episodes,
        seed=seed,
        episode_allocation="balanced",
        on_step=accumulate,
    )
    return {
        "average_return": metrics["eval/avg_reward"],
        "mean_episode_steps": metrics["eval/avg_length"],
        "failure_rate": metrics["eval/metrics/failure"],
        **{name: metrics[f"eval/metrics/{name}"] for name in _TRACKING},
    }


def evaluate_ppo(
    run_dir: Path, *, device: str, episodes: int, worlds: int, seed: int
) -> None:
    config = yaml.safe_load((run_dir / "ppo.yaml").read_text())
    training_env = run_dir / "env.yaml"
    if not training_env.is_file():
        training_env = Path(config["trainer"]["gym_config"])
    action = yaml.safe_load(training_env.read_text())["env"]["actions"][
        "joint_position"
    ]
    bounds = action["params"].get("normalized_bounds")
    eval_env = _TASK / "env.newton.yaml"
    if bounds is not None:
        eval_config = yaml.safe_load(eval_env.read_text())
        eval_config["env"]["actions"]["joint_position"]["params"][
            "normalized_bounds"
        ] = bounds
        eval_env = run_dir / "evaluation.env.yaml"
        eval_env.write_text(yaml.safe_dump(eval_config, sort_keys=False))
    config["trainer"]["gym_config"] = str(eval_env.resolve())
    discover_task_packages()
    execute_init_hooks()
    device = torch.device(device)
    runtime = build_gym_policy_runtime(
        config,
        device=device,
        num_envs=worlds,
        headless=True,
        renderer="no-render",
        gpu_id=device.index or 0,
        seed=seed,
    )
    try:
        runtime.policy.load_state_dict(_load_policy_state_dict(run_dir / "model.pt"))
        metrics = evaluate_runtime(runtime, episodes=episodes, seed=seed)
        write_report(
            run_dir / "evaluation.json",
            {
                "task_id": runtime.env_id,
                "episodes": episodes,
                "worlds": worlds,
                "seed": seed,
                "normalized_bounds": bounds,
                **metrics,
                "runtime": runtime_info(device),
            },
        )
    finally:
        runtime.close()
        SimulationManager.flush_cleanup_queue()


def compare(reference: list[Path], neural: list[Path], output: Path) -> None:
    def load(directories: list[Path]) -> dict[int, tuple[dict, dict]]:
        runs = {}
        for directory in directories:
            benchmark = json.loads((directory / "result.json").read_text())
            evaluation = json.loads((directory / "evaluation.json").read_text())
            seed = benchmark["seed"]
            if (
                seed in runs
                or benchmark["status"] != "passed"
                or benchmark["profiling"]
            ):
                raise ValueError(
                    f"Expected one completed, unprofiled benchmark for seed {seed}"
                )
            if evaluation["task_id"] != "ANYmalCFlatRL-v1":
                raise ValueError("The evaluation must use the official ANYmal-C task")
            runs[seed] = benchmark, evaluation
        return runs

    references, candidates = load(reference), load(neural)
    if not references or references.keys() != candidates.keys():
        raise ValueError("The two solvers must have matching training seeds")
    protocol = ("num_envs", "steps", "warmup", "measured_updates")
    comparisons = []
    full_protocol = set(references) == _SEEDS
    for seed in sorted(references):
        ref, ref_eval = references[seed]
        candidate, candidate_eval = candidates[seed]
        if (
            ref["backend"] != "newton"
            or candidate["backend"] != "newton_neural"
            or any(ref[name] != candidate[name] for name in protocol)
            or ref["runtime"]["gpu_uuid"] != candidate["runtime"]["gpu_uuid"]
            or any(
                ref["configuration"][key] != candidate["configuration"][key]
                for key in ("algorithm", "policy")
            )
            or any(
                ref_eval[key] != candidate_eval[key]
                for key in ("seed", "episodes", "worlds")
            )
            or ref_eval.get("normalized_bounds")
            != candidate_eval.get("normalized_bounds")
        ):
            raise ValueError(
                f"Mismatched benchmark or evaluation protocol for seed {seed}"
            )
        full_protocol &= (
            ref["num_envs"] == 4096
            and ref["steps"] == 24
            and ref["warmup"] + ref["measured_updates"] == 500
            and ref_eval["episodes"] == 256
        )
        comparisons.append(
            {
                "seed": seed,
                "ppo_speedup": candidate["summary"]["ppo_sps"]
                / ref["summary"]["ppo_sps"],
                **{
                    f"{key}_ratio": candidate_eval[key] / max(ref_eval[key], 1e-8)
                    for key in _TRACKING
                },
                "failure_rate_delta": candidate_eval["failure_rate"]
                - ref_eval["failure_rate"],
                "dexuni_return": ref_eval["average_return"],
                "neural_return": candidate_eval["average_return"],
            }
        )
    score_names = (
        "ppo_speedup",
        *[f"{key}_ratio" for key in _TRACKING],
        "failure_rate_delta",
    )
    scores = {name: median(row[name] for row in comparisons) for name in score_names}
    passed = (
        full_protocol
        and scores["ppo_speedup"] >= 1.2
        and all(scores[f"{name}_ratio"] <= 1.10 for name in _TRACKING)
        and scores["failure_rate_delta"] <= 0.05
    )
    write_report(
        output,
        {
            "qualified": passed,
            "full_protocol": full_protocol,
            "median": scores,
            "seeds": comparisons,
        },
    )
