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
"""Execute the paired seed-11 manipulation suite in a dedicated benchmark worker."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

from .run_rigid_comparison import _diff_command, _STEPS

__all__ = ["run_case"]


def _command(task: str, method: str, out: Path) -> list[str]:
    """Use the paired physical environment even for the model-free baseline."""
    cmd = _diff_command(task, "apg" if method == "ppo" else method, out)
    if method == "ppo":
        cmd[cmd.index("--method") + 1] = "ppo"
        if "--fixed-updates" in cmd:
            cmd.remove("--fixed-updates")
        if "--study-bptt" in cmd:
            pos = cmd.index("--study-bptt")
            del cmd[pos : pos + 2]
    return cmd


def _train(task: str, method: str, out: Path) -> tuple[Path, dict[str, Any]]:
    cmd = _command(task, method, out)
    (out / "command.json").write_text(json.dumps(cmd, indent=2))
    subprocess.run(cmd, check=True)
    prefix = "native_cube" if task == "cube" else task
    root = out / f"{prefix}_{method}_11"
    meta = json.loads((root / "complete.json").read_text())
    history = meta["validations"]
    if (
        len(history) != 9
        or history[-1]["steps"] != _STEPS
        or not (root / "final.pt").is_file()
    ):
        raise RuntimeError("Missing full-budget model or validation history")
    if task == "forge_gear":
        release = out / "release"
        subprocess.run(
            [
                sys.executable,
                "-m",
                f"{__package__}.evaluate_gear_release",
                str(root / "final.pt"),
                "--out",
                str(release),
                "--refine-release",
            ],
            check=True,
        )
        meta["release"] = json.loads((release / "seat.json").read_text())
    return root, meta


def _metrics(task: str, path: Path, result: dict[str, Any]) -> dict[str, Any]:
    test = result["test"]
    with np.load(path / "test.npz", allow_pickle=False) as x:
        if task == "cube":
            mask = (x["valid"].astype(bool) & x["hit"].astype(bool)).any(0)
            key = "hits"
        elif task in ("pin", "forge_nut"):
            index = 148 if task == "pin" else 448
            mask = x["isaac_valid"][index].astype(bool)
            key = "isaac_timeout"
        elif task == "forge_gear":
            # The standard rollout has 150 controls. Check the separate 250-step
            # hold and full 100-step physical release before assigning credit.
            release = (
                path / "release"
                if (path / "release").is_dir()
                else path.parent / "release"
            )
            test = json.loads((release / "seat.json").read_text())
            with np.load(release / "seat.npz") as seat:
                if not np.array_equal(seat["initial"], x["initial"]):
                    raise ValueError(
                        "Release and standard rollouts must start from the same state"
                    )
                mask = seat["passed"].astype(bool) & seat["held"].astype(bool)
            key = "safe350"
        elif task == "forge_pin":
            loads = x["load_limit_n"]
            mask = x["trace"][-1, :, 3].astype(bool) & (
                loads[..., 0] <= loads[..., 1]
            ).all(0)
            key = "safe_hits"
        elif task in ("openarm", "sheet"):
            steps = 25 if task == "openarm" else 15
            mask = (
                x["grasp"][-steps:, :, 2].astype(bool)
                & x["trace"][-steps:, :, 1:3].all(2)
            ).all(0)
            key = "opposed_hits"
        else:
            mask = x["trace"][-1, :, 3].astype(bool)
            key = "strict"
        if mask.shape != (256,) or int(mask.sum()) != test[key]:
            raise ValueError(
                "The primary result must agree with recorded held-out trajectories"
            )
        extra = dict(held_out_successes=int(mask.sum()), held_out_episodes=mask.size)
        if "isaac_valid" in x:
            valid = x["isaac_valid"].astype(bool)
            extra.update(
                reference_ever=float(valid.any(0).mean()),
                reference_final=float(valid[-1].mean()),
            )
        if "trace" in x:
            extra["terminal_task_success"] = float(x["trace"][-1, :, 3].mean())
        primary = mask
        if task == "nist":
            shared = [
                f"{shape}{d}"
                for shape in ("round", "rectangular")
                for d in (4, 8, 12, 16)
            ] + ["nut16"]
            common = np.isin(x["part"], shared)
            if int(common.sum()) != 193 or set(x["part"][common]) != set(shared):
                raise ValueError("NIST comparison requires the nine shared presets")
            primary = mask[common]
            extra.update(
                shared_successes=int(primary.sum()), shared_episodes=primary.size
            )
        if task == "forge_gear":
            extra.update(
                safe150=test["safe150"],
                safe250=test["safe250"],
                p95_350_n=test["p95_350_n"],
            )
        return dict(
            primary_success_rate=float(primary.mean()),
            strict_success_rate=float(mask.mean()),
            specialist_metrics=extra,
        )


def run_case(
    *,
    task: str,
    method: str,
    seed: int,
    work_dir: Path,
    device: str,
    eval_only: bool,
    checkpoint: Path | None,
    eval_seed: int,
    eval_episodes: int,
    num_envs: int | None,
    iterations: int | None,
) -> dict[str, Any]:
    """Train or replay one method using the fixed budget, controller and reset stream."""
    if seed != 11 or eval_episodes != 256 or method not in {"apg", "shac", "ppo"}:
        raise ValueError("Expected a seed-11 paired run with 256 held-out scenes")
    if (
        device not in {"cuda:0", "cuda"}
        or iterations is not None
        or num_envs is not None
    ):
        raise ValueError(
            "Select one GPU with CUDA_VISIBLE_DEVICES and use the fixed task budget"
        )
    if eval_only != (checkpoint is not None):
        raise ValueError("Supply a checkpoint for replay only")
    start = time.perf_counter()
    if checkpoint is not None:
        from .replay_manipulation import replay

        root = work_dir
        result = replay(task, method, checkpoint, root)
    else:
        root, result = _train(task, method, work_dir)
        checkpoint = root / "final.pt"
    if (
        result["holdout"] != eval_seed
        or result["steps"] != _STEPS
        or result["seed"] != seed
        or result["method"] != method
    ):
        raise ValueError("Mismatched checkpoint, budget or holdout")
    metrics = _metrics(task, root, result)
    elapsed = time.perf_counter() - start
    metrics.update(
        avg_return=result["test"]["eval_return"],
        checkpoint_path=str(checkpoint),
        wall_time_s=elapsed,
        val_seed=1500100 if task == "cube" else 610034,
        total_steps=0 if eval_only else _STEPS,
    )
    if not eval_only:
        metrics.update(
            num_envs=result["worlds"],
            horizon_h=result.get("update_horizon", result.get("horizon")),
            peak_vram_mb=result["validations"][-1]["peak_mib"],
            training_sps=_STEPS / result["validations"][-1]["train_seconds"],
        )
    return metrics
